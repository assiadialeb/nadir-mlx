"""The linear attention of a layer, in one GPU program instead of a dozen (MLX-279).

Three layers out of four of the recent Qwen models, of Kimi and of GLM 5 do not look back at the whole text: they
keep a summary of it ("state"), corrected at each token ("gated delta"). mlx-lm and mlx-vlm launch one program for
the short convolution, one for its activation, two or more to normalize, one for the correction, and so on.

Here one program does all that lies between the projections of the layer. Each head has its own threadgroup.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, NamedTuple
from zlib import crc32

import mlx.core as mx
import mlx.nn as nn

from orchestrator import fused_long_texts as long_texts

logger = logging.getLogger(__name__)

# For all the requests together, and for one. Above, that is the reading of a prompt: the engine is made for it.
MOST_TOKENS = 32
MOST_TOKENS_EACH = 8
_EPS = 1e-6
_NOTES = "_nadir_linear_attention"
_state = {"broken": False}
_proven: set[Any] = set()

_SOURCE = r"""
  constexpr int C = 2 * HK * DK + HV * DV;
  constexpr int P = DK / 32;
  constexpr int ROWS = DV / GROUPS;
  const uint head = threadgroup_position_in_grid.y;
  const uint request = head / HV, hv = head % HV, hk = hv / (HV / HK);
  const uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
  const uint me = thread_position_in_threadgroup.x;

  auto conv = [&](int t, uint c) {
    float sum = 0;
    for (int i = 0; i < KS; i++) {
      const int at = t + i - (KS - 1);
      const float x = at < 0 ? float(past[(int(request) * (KS - 1) + t + i) * C + c]) : float(qkv[(int(request) * L + at) * C + c]);
      sum += x * float(conv_w[c * KS + i]);
    }
    return sum / (1.0f + metal::exp(-sum));
  };
  auto sigmoid = [](float x) { return 1.0f / (1.0f + metal::exp(-x)); };

  // The last tokens, that the convolution of the next ones wants.
  auto keep_last = [&](uint c) {
    for (int i = 0; i < KS - 1; i++) {
      const int at = L + i - (KS - 1);
      kept[(request * (KS - 1) + i) * C + c] =
          at < 0 ? past[(int(request) * (KS - 1) + L + i) * C + c] : qkv[(int(request) * L + at) * C + c];
    }
  };
  if (me < DV) {
    keep_last(2 * HK * DK + hv * DV + me);
  }
  if (me < DK && hv % (HV / HK) == 0) {
    keep_last(hk * DK + me);
    keep_last((HK + hk) * DK + me);
  }

  threadgroup float answers[L * DV];
  threadgroup float squares[L * GROUPS];
  float state[ROWS][P];
  const device auto* before = state_in + (head * DV + group * ROWS) * DK + P * lane;
  for (int r = 0; r < ROWS; r++) {
    for (int i = 0; i < P; i++) state[r][i] = float(before[r * DK + i]);
  }

  for (int t = 0; t < L; t++) {
    const uint at = (request * L + t) * HV + hv;
    float q[P], k[P], keep[P];
    float q_sum = 0, k_sum = 0;
    for (int i = 0; i < P; i++) {
      const uint d = hk * DK + P * lane + i;
      q[i] = conv(t, d);
      k[i] = conv(t, HK * DK + d);
      q_sum += q[i] * q[i];
      k_sum += k[i] * k[i];
    }
    const float q_scale = metal::rsqrt((simd_sum(q_sum) + QK_EPS) * float(DK));
    const float k_scale = metal::rsqrt(simd_sum(k_sum) + QK_EPS);
    const float rate = metal::exp(float(A_log[hv]));
    for (int i = 0; i < P; i++) {
      q[i] *= q_scale;
      k[i] *= k_scale;
      if (i == 0 || EACH) {
        const uint d = EACH ? hv * DK + P * lane + i : hv;
        const float x = float(a[EACH ? at * DK + P * lane + i : at]) + float(dt_bias[d]);
        keep[i] = SAFE ? metal::exp(LOWER * sigmoid(rate * x))
                       : metal::exp(-rate * (metal::max(x, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(x)))));
      } else {
        keep[i] = keep[0];
      }
    }
    const float beta = sigmoid(float(b[at]));

    float square = 0;
    for (int r = 0; r < ROWS; r++) {
      const uint row = group * ROWS + r;
      float known = 0;
      for (int i = 0; i < P; i++) {
        state[r][i] *= keep[i];
        known += state[r][i] * k[i];
      }
      const float change = (conv(t, 2 * HK * DK + hv * DV + row) - simd_sum(known)) * beta;
      float answer = 0;
      for (int i = 0; i < P; i++) {
        state[r][i] += k[i] * change;
        answer += state[r][i] * q[i];
      }
      answer = simd_sum(answer);
      square += answer * answer;
      if (lane == 0) answers[t * DV + row] = answer;
    }
    if (lane == 0) squares[t * GROUPS + group] = square;
    __HISTORY__
  }

  device auto* after = state_out + (head * DV + group * ROWS) * DK + P * lane;
  for (int r = 0; r < ROWS; r++) {
    for (int i = 0; i < P; i++) after[r * DK + i] = state[r][i];
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int t = 0; t < L; t++) {
    float square = 0;
    for (int g = 0; g < GROUPS; g++) square += squares[t * GROUPS + g];
    const float scale = metal::rsqrt(square / float(DV) + NORM_EPS);
    const uint at = ((request * L + t) * HV + hv) * DV;
    for (uint r = me; r < DV; r += 32 * GROUPS) {
      const float x = float(gate[at + r]);
      y[at + r] = T(answers[t * DV + r] * scale * float(norm_w[r]) * (SILU ? x : 1.0f) * sigmoid(x));
    }
  }
"""
# Fast generation (MTP) goes back to the state after the last token it keeps.
_HISTORY = r"""
    if (t < L - 1) {
      device auto* now = states + (((request * (L - 1) + t) * HV + hv) * DV + group * ROWS) * DK + P * lane;
      for (int r = 0; r < ROWS; r++) {
        for (int i = 0; i < P; i++) now[r * DK + i] = state[r][i];
      }
    }
"""


class _Shape(NamedTuple):
    """What makes one program different from another."""

    dtype: mx.Dtype
    heads: tuple[int, int]
    widths: tuple[int, int]
    kernel: int
    qk_eps: float
    norm_eps: float
    lower_bound: float | None
    keeps_each: bool  # One rate of forgetting for each number of a key, not one for each head.
    has_silu: bool


class _Layer(NamedTuple):
    shape: _Shape
    weights: tuple[mx.array, ...]  # conv, A_log, dt_bias, norm


class _Text(NamedTuple):
    """The tokens to read, and what the cache knows of those before: nothing at the start of a text."""

    tokens: int
    is_long: bool
    keeps_history: bool
    pasts: list[mx.array]
    state: mx.array | None


class _Projected(NamedTuple):
    qkv: mx.array
    gate: mx.array
    a: mx.array
    b: mx.array


def fused_qwen(net: nn.Module, x: mx.array, mask: Any, cache: Any, linears: Any = None, qk_eps: float = _EPS) -> Any:
    """``linears`` computes several projections of the same numbers, where the engine has its own way for it."""
    if getattr(net, "sharding_group", None) is not None:
        return None

    def project() -> _Projected:
        if "in_proj_qkvz" in net:
            *qkv, gate, b, a = net.fix_query_key_value_ordering(net.in_proj_qkvz(x), net.in_proj_ba(x))
            qkv = mx.concatenate([part.reshape(*x.shape[:2], -1) for part in qkv], axis=-1)
        elif linears is not None:
            qkv, gate, b, a = linears((net.in_proj_qkv, net.in_proj_z, net.in_proj_b, net.in_proj_a), x)
        else:
            qkv, gate = net.in_proj_qkv(x), net.in_proj_z(x)
            b, a = net._project_gates(x) if hasattr(net, "_project_gates") else (net.in_proj_b(x), net.in_proj_a(x))
        return _Projected(qkv, gate, a, b)

    def read() -> _Layer:
        shape = _Shape(
            net.conv1d.weight.dtype, (net.num_k_heads, net.num_v_heads), (net.head_k_dim, net.head_v_dim),
            net.conv_kernel_size, qk_eps, net.norm.eps, None, False, getattr(net.norm, "activation", "silu") != "sigmoid",
        )
        return _Layer(shape, (net.conv1d.weight, net.A_log, net.dt_bias, net.norm.weight))

    return _fused(net, x, mask, cache, read, project)


def fused_kimi_k3(net: nn.Module, x: mx.array, mask: Any, cache: Any) -> Any:
    def project() -> _Projected:
        gate = net.g_proj(x) if net.use_full_rank_gate else net.g_b_proj(net.g_a_proj(x))
        return _Projected(net.qkv_proj(x), gate, net.f_b_proj(net.f_a_proj(x)), net.b_proj(x))

    return _fused(net, x, mask, cache, lambda: _read_kimi(net, net.qkv_conv.conv.weight), project)


def fused_glm5(net: nn.Module, x: mx.array, mask: Any, cache: Any, linear: Any) -> Any:
    def project() -> _Projected:
        f_a, b, g_a = mx.split(linear(net.fbg_a_proj, x), (net.head_dim, net.head_dim + net.num_heads), axis=-1)
        return _Projected(linear(net.qkv_proj, x), linear(net.g_b_proj, g_a), linear(net.f_b_proj, f_a), b)

    return _fused(net, x, mask, cache, lambda: _read_kimi(net, net.qkv_conv.conv.weight), project)


def fused_kimi_linear(net: nn.Module, x: mx.array, mask: Any, cache: Any, is_mean: bool) -> Any:
    """``is_mean`` says that this engine adds its small number to the mean of the squares, not to their sum."""
    def project() -> _Projected:
        qkv = mx.concatenate([net.q_proj(x), net.k_proj(x), net.v_proj(x)], axis=-1)
        return _Projected(qkv, net.g_b_proj(net.g_a_proj(x)), net.f_b_proj(net.f_a_proj(x)), net.b_proj(x))

    def read() -> _Layer:
        weights = [conv.conv.weight for conv in (net.q_conv, net.k_conv, net.v_conv)]
        return _read_kimi(net, _joined(net, weights), net.head_dim * _EPS if is_mean else _EPS)

    return _fused(net, x, mask, cache, read, project, parts=3)


def _joined(net: nn.Module, weights: list[mx.array]) -> mx.array:
    known = net.__dict__.get(_NOTES)
    if known is None or any(old is not new for old, new in zip(known[0], weights, strict=True)):
        known = net.__dict__[_NOTES] = (weights, mx.concatenate(weights, axis=0))
    return known[1]


def _read_kimi(net: nn.Module, weight: mx.array, qk_eps: float = _EPS) -> _Layer:
    shape = _Shape(
        weight.dtype, (net.num_heads, net.num_heads), (net.head_dim, net.head_dim), net.conv_kernel, qk_eps,
        net.o_norm.eps, getattr(net, "lower_bound", None), True, False,
    )
    return _Layer(shape, (weight, net.A_log, net.dt_bias, net.o_norm.weight))


def _fused(net: nn.Module, x: mx.array, mask: Any, cache: Any, read: Any, project: Any, parts: int = 1) -> Any:
    """The answer of the layer before its last projection, or None when the engine must compute it.

    ``parts`` says if the cache keeps one past for the three projections, or one for each.
    """
    if _state["broken"] or net.training or mask is not None or cache is None or x.ndim != 3:
        return None
    text = _text(x, cache, parts)
    if text is None:
        return None
    try:
        done = _compute(read(), text, x, project)
    except Exception:  # The model must answer in any case.
        _state["broken"] = True
        logger.warning("The fused linear attention failed: this model answers at its ordinary speed.", exc_info=True)
        return None
    if done is None:
        return None
    answer, window, kept, states = done
    _remember(cache, parts, window if getattr(cache, "history_capacity", 0) else None, kept, text.tokens, states)
    return answer


def _text(x: mx.array, cache: Any, parts: int) -> _Text | None:
    requests, tokens = x.shape[:2]
    is_long = tokens >= long_texts.FEWEST_TOKENS
    is_short = 1 <= tokens <= MOST_TOKENS_EACH and requests * tokens <= MOST_TOKENS
    keeps_history = bool(getattr(cache, "history_capacity", 0)) and tokens > 1
    if not (is_long or is_short) or cache.lengths is not None or keeps_history and (parts > 1 or is_long):
        return None
    # A cache may hold more after the state: Qwen3.8 puts the memory of its word groups there.
    known = [cache[index] is not None for index in range(parts + 1)]
    if not all(known) and (any(known) or not is_long):
        return None
    pasts = [cache[index] for index in range(parts)]
    return _Text(tokens, is_long, keeps_history, pasts if all(known) else [], cache[parts])


def _compute(layer: _Layer, text: _Text, x: mx.array, project: Any) -> tuple[Any, ...] | None:
    """The answer, the numbers that the convolution read, its last ones, and the states."""
    shape = layer.shape
    if text.is_long and shape.widths[0] != shape.widths[1]:
        return None
    if text.pasts:
        past, state = mx.concatenate(text.pasts, axis=-1) if len(text.pasts) > 1 else text.pasts[0], text.state
    else:
        past, state = _nothing_read(shape, x.shape[0])
    if not _fits(shape, layer.weights, x, past, state):
        return None
    projected = project()
    if text.is_long:
        answer, kept, *states = _read_long(layer, past, projected, state)
    else:
        answer, kept, *states = _run(layer, past, projected, state, text.tokens, text.keeps_history)
    proof = (shape, text.is_long or text.tokens, text.keeps_history)
    if proof not in _proven:
        mx.eval(answer)  # The first use compiles the program: what Metal refuses must show before the cache changes.
        _proven.add(proof)
    return answer, mx.concatenate([past, projected.qkv], axis=1), kept, states


def _nothing_read(shape: _Shape, requests: int) -> tuple[mx.array, mx.array]:
    (key_heads, heads), (key, value) = shape.heads, shape.widths
    past = mx.zeros((requests, shape.kernel - 1, 2 * key_heads * key + heads * value), dtype=shape.dtype)
    return past, mx.zeros((requests, heads, value, key), dtype=mx.float32)


def _fits(shape: _Shape, weights: tuple[mx.array, ...], x: mx.array, past: mx.array, state: mx.array) -> bool:
    (key_heads, heads), (key, value) = shape.heads, shape.widths
    channels = 2 * key_heads * key + heads * value
    return (
        mx.metal.is_available() and mx.default_device() == mx.gpu
        and shape.dtype in (mx.bfloat16, mx.float16) and x.dtype == past.dtype == shape.dtype and state.dtype == mx.float32
        and key % 32 == 0 and value % 32 == 0 and heads % key_heads == 0
        and weights[0].shape == (channels, shape.kernel, 1)
        and past.shape == (x.shape[0], shape.kernel - 1, channels) and state.shape == (x.shape[0], heads, value, key)
    )


def _read_long(layer: _Layer, past: mx.array, projected: _Projected, state: mx.array) -> list[mx.array]:
    """The recurrence of the engine is made for long texts: only what lies around it changes."""
    shape, (conv, rates, bias, weight) = layer.shape, layer.weights
    heads, key = shape.heads[1], shape.widths[0]
    qkv = long_texts.prepare_attention(past, projected.qkv, conv, shape.heads, key, shape.qk_eps)
    a = projected.a
    if shape.keeps_each:
        a, rates, bias = a.reshape(*a.shape[:2], heads, key), rates.reshape(heads, 1), bias.reshape(heads, key)
    y, state = long_texts.recurrence(qkv, a, projected.b, rates, bias, state, shape.lower_bound)
    answer = long_texts.finish_attention(y, projected.gate, weight, shape.norm_eps, shape.has_silu)
    return [answer, mx.contiguous(projected.qkv[:, 1 - shape.kernel:]), state]


def _run(
    layer: _Layer, past: mx.array, projected: _Projected, state: mx.array, tokens: int, keeps_history: bool,
) -> list[mx.array]:
    shape = layer.shape
    (key_heads, heads), (key, value) = shape.heads, shape.widths
    requests = past.shape[0]
    # Measured on M5: for one request the heads leave the GPU idle, and more threads for each are faster.
    groups = 16 if requests == 1 else 8
    states = [(requests, tokens - 1, *state.shape[1:])] if keeps_history else []
    return _program(shape.qk_eps, shape.norm_eps, shape.lower_bound, keeps_history)(
        inputs=[past, projected.qkv, projected.gate, projected.a, projected.b, state, *layer.weights],
        template=[
            ("T", shape.dtype), ("HK", key_heads), ("HV", heads), ("DK", key), ("DV", value), ("KS", shape.kernel),
            ("L", tokens), ("GROUPS", groups), ("EACH", shape.keeps_each), ("SAFE", shape.lower_bound is not None),
            ("SILU", shape.has_silu),
        ],
        grid=(32 * groups, requests * heads, 1), threadgroup=(32 * groups, 1, 1),
        output_shapes=[(requests, tokens, heads * value), past.shape, state.shape, *states],
        output_dtypes=[shape.dtype, shape.dtype, mx.float32, *[mx.float32] * len(states)],
    )


@lru_cache(maxsize=None)
def _program(qk_eps: float, norm_eps: float, lower_bound: float | None, keeps_history: bool) -> Any:
    source = _SOURCE.replace("__HISTORY__", _HISTORY if keeps_history else "")
    for name, value in (("QK_EPS", qk_eps), ("NORM_EPS", norm_eps), ("LOWER", lower_bound or 0.0)):
        source = source.replace(name, f"({value:.9e}f)")
    return mx.fast.metal_kernel(
        name=f"nadir_linear_attention_{crc32(source.encode()):08x}",  # mlx compiles again when a name changes its source.
        input_names=["past", "qkv", "gate", "a", "b", "state_in", "conv_w", "A_log", "dt_bias", "norm_w"],
        output_names=["y", "kept", "state_out", *["states"] * keeps_history], source=source,
    )


def _remember(cache: Any, parts: int, window: Any, kept: mx.array, tokens: int, states: list[mx.array]) -> None:
    """As the engine does: mlx-vlm's cache keeps what fast generation needs to go back, mlx-lm's is a list."""
    if parts > 1:
        for index, part in enumerate([*mx.split(kept, parts, axis=-1), states[0]]):
            cache[index] = part
    elif window is not None:
        cache.update_window(0, window, kept.shape[1])
        cache.update_recurrent(1, tokens, lambda _state, _steps: (None, *states))
    else:
        cache[0], cache[1] = kept, states[0]
    cache.advance(tokens)
