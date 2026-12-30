"""Reading a long text: fewer passes over the memory (MLX-288).

For thousands of tokens at once, mlx multiplies fast. What costs is all that lies between two products: each small
operation reads and writes all the numbers again. Here one program does several of them in a single pass.
What does not fit is computed by the engine, as before.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from orchestrator.vendor.gpu_programs import recurrence as metal

logger = logging.getLogger(__name__)

FEWEST_TOKENS = 9
_THREADS = 256
_TYPES = (mx.bfloat16, mx.float16)
_state = {"broken": False}
_proven: set[Any] = set()

# Each group of numbers is divided by its size, and multiplied by its weights, that are centred on zero.
_NORM = r"""
  const uint me = thread_position_in_threadgroup.x, group = thread_position_in_grid.y;
  const uint lane = thread_index_in_simdgroup, team = simdgroup_index_in_threadgroup;
  constexpr int EACH = (H + THREADS - 1) / THREADS;
  const size_t base = size_t(group) * H;
  threadgroup float parts[32];
  float v[EACH], square = 0;
  for (int i = 0; i < EACH; i++) {
    const uint c = me + i * THREADS;
    v[i] = c < H ? float(x[base + c]) : 0.0f;
    square += v[i] * v[i];
  }
  square = simd_sum(square);
  if (lane == 0) parts[team] = square;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  square = lane < simdgroups_per_threadgroup ? parts[lane] : 0.0f;
  const float scale = metal::rsqrt(simd_sum(square) / float(H) + eps[0]);
  const uint row = (group % GROUPS) * H;
  for (int i = 0; i < EACH; i++) {
    const uint c = me + i * THREADS;
    if (c < H) y[base + c] = T(v[i] * scale * (1.0f + float(weight[row + c])));
  }
"""

# The same, with what the last block answered: its share for each stream is added on the way.
_ADD_AND_NORM = (
    _NORM.replace("v[i] = c < H ? float(x[base + c]) : 0.0f;", """v[i] = 0;
    if (c < H) {
      const T sum = T(float(x[base + c]) + float(branch[size_t(group / GROUPS) * H + c]) * float(share[group]));
      written[base + c] = sum;
      v[i] = float(sum);
    }""")
)

# The streams become one: the mean of all, each number with its own weight. The same pass multiplies them by a small
# table: how much of the next answer goes back to each stream.
_MIX = r"""
  const uint me = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup;
  const size_t token = thread_position_in_grid.y;
  threadgroup float4 parts[32];
  float4 back = 0;
  for (uint c = me; c < H; c += THREADS) {
    float sum = 0;
    for (uint i = 0; i < 4; i++) {
      const float v = float(x[(token * 4 + i) * H + c]);
      sum += v / (1.0f + metal::exp(-float(gate[(token * 4 + i) * H + c])));
      for (uint j = 0; j < 4; j++) back[j] += v * table[(j * 4 + i) * H + c];
    }
    y[token * H + c] = T(sum / 4);
  }
  back = simd_sum(back);
  if (lane == 0) parts[simdgroup_index_in_threadgroup] = back;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  back = simd_sum(lane < simdgroups_per_threadgroup ? parts[lane] : float4(0));
  if (me < 4) share[token * 4 + me] = T(2.0f / (1.0f + metal::exp(-back[me] / 4)));
"""

# The answers are sorted by expert: this reads those of each token where they are, instead of sorting them back.
_ADD_EXPERTS = r"""
  const uint c = thread_position_in_grid.x, token = thread_position_in_grid.y;
  float sum = 0;
  for (uint i = 0; i < ROUTES; i++) {
    sum += float(x[size_t(places[token * ROUTES + i]) * H + c]) * float(shares[token * ROUTES + i]);
  }
  y[size_t(token) * H + c] = T(sum);
"""

# Before the recurrence of a linear attention: the short convolution, its activation and the size of each head.
_PREPARE = r"""
  constexpr int P = W / 32, C = (2 * HK + HV) * W;
  const int L = qkv_shape[1];  // Not a constant: Metal would compile again for each length.
  const uint head = thread_position_in_grid.y, token = thread_position_in_grid.z, lane = thread_position_in_grid.x;
  const int request = token / L, t = token % L;
  float v[P], square = 0;
  for (int i = 0; i < P; i++) {
    const uint c = head * W + lane + i * 32;
    float sum = 0;
    for (int j = 0; j < KS; j++) {
      const int at = t + j - (KS - 1);
      sum += float(conv_w[c * KS + j]) *
             (at < 0 ? float(past[(request * (KS - 1) + t + j) * C + c]) : float(qkv[(size_t(request) * L + at) * C + c]));
    }
    v[i] = sum / (1.0f + metal::exp(-sum));
    square += v[i] * v[i];
  }
  float scale = 1;
  if (head < 2 * HK) scale = metal::rsqrt((simd_sum(square) + eps[0]) * (head < HK ? float(W) : 1.0f));
  for (int i = 0; i < P; i++) {
    const uint d = lane + i * 32;
    const T value = T(v[i] * scale);
    if (head < HK) q[(size_t(token) * HK + head) * W + d] = value;
    else if (head < 2 * HK) k[(size_t(token) * HK + head - HK) * W + d] = value;
    else out[(size_t(token) * HV + head - 2 * HK) * W + d] = value;
  }
"""

# After it: the size of each head again, and the gate.
_FINISH = r"""
  constexpr int P = W / 32;
  const uint lane = thread_position_in_grid.x;
  const size_t base = size_t(thread_position_in_grid.y) * W + lane;
  float v[P], square = 0;
  for (int i = 0; i < P; i++) {
    v[i] = float(x[base + i * 32]);
    square += v[i] * v[i];
  }
  const float scale = metal::rsqrt(simd_sum(square) / float(W) + eps[0]);
  for (int i = 0; i < P; i++) {
    const float g = float(gate[base + i * 32]);
    y[base + i * 32] = T(v[i] * scale * float(weight[lane + i * 32]) * (SILU ? g : 1.0f) / (1.0f + metal::exp(-g)));
  }
"""
_PROGRAMS = {
    "norm": (["x", "weight", "eps"], ["y"], _NORM),
    "add_and_norm": (["x", "weight", "eps", "branch", "share"], ["y", "written"], _ADD_AND_NORM),
    "mix": (["x", "gate", "table"], ["y", "share"], _MIX),
    "add_experts": (["x", "places", "shares"], ["y"], _ADD_EXPERTS),
    "prepare_attention": (["past", "qkv", "conv_w", "eps"], ["q", "k", "out"], _PREPARE),
    "recurrence": (["q", "k", "v", "g", "beta", "state_in", "T"], ["y", "state_out"], metal.source()),
    "finish_attention": (["x", "gate", "weight", "eps"], ["y"], _FINISH),
}


@lru_cache(maxsize=None)
def _program(name: str) -> Any:
    takes, gives, source = _PROGRAMS[name]
    return mx.fast.metal_kernel(name=f"nadir_long_{name}", input_names=takes, output_names=gives, source=source)


def _launch(name: str, inputs: list[mx.array], sizes: dict[str, Any], grid: tuple[int, int, int], shapes: list[Any]) -> list[mx.array]:
    dtype = inputs[0].dtype
    answers = _program(name)(
        inputs=inputs, template=[("T", dtype), *sizes.items()], grid=grid, threadgroup=(min(grid[0], _THREADS), 1, 1),
        output_shapes=shapes, output_dtypes=[dtype] * len(shapes),
    )
    proof = (name, dtype, *sizes.values())
    if proof not in _proven:
        mx.eval(answers)  # Metal compiles at the first use: a failure must show here.
        _proven.add(proof)
    return answers


def _number(value: float) -> mx.array:
    return mx.full((8,), value, dtype=mx.float32)  # Metal gives shorter lists in another kind of memory.


def _is_long(x: mx.array) -> bool:
    """For all the requests together."""
    is_served = not _state["broken"] and x.ndim == 3 and x.dtype in _TYPES and mx.default_device() == mx.gpu
    return is_served and x.shape[0] * x.shape[1] >= FEWEST_TOKENS


def _give_up(what: str) -> None:
    _state["broken"] = True
    logger.warning("The programs for long texts failed on %s: this model reads at its ordinary speed.", what, exc_info=True)


def norm(module: nn.Module, x: mx.array, *added: mx.array) -> Any:
    """The answer of ``Qwen4ExpRMSNorm``, or None when mlx-vlm must compute it.

    ``added`` is what the last block answered and its share for each stream. Both the norm and the sum are then given.
    """
    size, width = module.group_size or x.shape[-1], x.shape[-1]
    if not _is_long(x) or not 32 <= size <= _THREADS * 32 or module.weight.shape != (width,):
        return None
    groups = width // size
    try:
        answers = _launch(
            "add_and_norm" if added else "norm", [x, module.weight, _number(module.eps), *added],
            {"H": size, "GROUPS": groups, "THREADS": _THREADS},
            (_THREADS, x.shape[0] * x.shape[1] * groups, 1), [x.shape] * (2 if added else 1),
        )
        return answers if added else answers[0]
    except Exception:  # The model must answer in any case.
        return _give_up("a normalization")


def connection(module: nn.Module, activate: Any, streams: mx.array, *added: mx.array) -> Any:
    """The answer of ``Qwen4ExpGatedResidual`` once ``added`` is in the streams, or None."""
    size, table = module.hidden_size, _table(module.get("block_inject_weight"))
    done = None if table is None or module.hc_count != 4 else norm(module.hc_norm, streams, *added)
    if done is None:
        return None
    normed, streams = done if added else (done, streams)
    gate = module.input_mix_weight_up(activate(module.input_mix_weight_down(normed)))
    requests, tokens, _width = normed.shape
    try:
        mixed, share = _launch(
            "mix", [normed, gate, table], {"H": size, "THREADS": _THREADS}, (_THREADS, requests * tokens, 1),
            [(requests, tokens, size), (requests, tokens, 4)],
        )
    except Exception:  # The model must answer in any case.
        return _give_up("a hyper-connection")
    return mixed, streams, share


def _table(layer: Any) -> Any:
    """The weights of a very small projection, as ordinary numbers. They are kept beside it, with what they come from."""
    if type(layer) not in (nn.Linear, nn.QuantizedLinear) or "bias" in layer:
        return None
    known = layer.__dict__.get("_nadir_table")
    if known is None or known[0] is not layer.weight:
        weights = layer.weight
        if type(layer) is nn.QuantizedLinear:
            scales, biases = layer.scales.astype(mx.float32), layer.get("biases")
            biases = None if biases is None else biases.astype(mx.float32)
            weights = mx.dequantize(weights, scales, biases, layer.group_size, layer.bits, layer.mode)
        known = layer.__dict__["_nadir_table"] = (layer.weight, weights.astype(mx.float32))
        mx.eval(known[1])
    return known[1]


def experts(block: nn.Module, x: mx.array, family: Any) -> Any:
    """The answer of a whole block of experts, or None. ``family`` is a ``fused_expert_blocks.Family``."""
    if not _is_long(x) or "expert_bias" in block:
        return None
    routes, only_chosen = getattr(block, family.routes), family.only_chosen
    if isinstance(only_chosen, str):
        only_chosen = getattr(block, only_chosen)
    try:
        scores = block[family.score](x).reshape(x.shape[0] * x.shape[1], -1)
        chosen = mx.argpartition(scores, kth=-routes, axis=-1)[:, -routes:]
        if not only_chosen:
            scores = mx.softmax(scores.astype(mx.float32), axis=-1)
        shares = mx.take_along_axis(scores, chosen, axis=-1).astype(mx.float32)
        if only_chosen:
            shares = mx.softmax(shares, axis=-1)
        y = _ask_experts(block[family.experts], x, chosen, shares)
    except Exception:  # The model must answer in any case.
        return _give_up("a block of experts")
    if "shared_expert" not in block:
        return y
    opening = block._shared_expert_scale(x) if hasattr(block, "_shared_expert_scale") else mx.sigmoid(block.shared_expert_gate(x))
    return y + opening * block.shared_expert(x)


def _ask_experts(layers: nn.Module, x: mx.array, chosen: mx.array, shares: mx.array) -> mx.array:
    tokens, routes = chosen.shape
    order = mx.argsort(chosen.flatten())
    places = mx.put_along_axis(mx.zeros_like(order), order, mx.arange(order.size, dtype=order.dtype), axis=0)
    which, rows = chosen.flatten()[order], x.reshape(tokens, 1, -1)[order // routes]
    up = layers.up_proj(rows, which, sorted_indices=True)
    gate = layers.gate_proj(rows, which, sorted_indices=True)
    answers = layers.down_proj(layers.activation(up, gate), which, sorted_indices=True)
    return _launch(
        "add_experts", [answers, places, shares], {"H": x.shape[-1], "ROUTES": routes}, (x.shape[-1], tokens, 1), [x.shape],
    )[0]


def prepare_attention(past: mx.array, qkv: mx.array, conv: mx.array, heads: tuple[int, int], width: int, eps: float) -> list[mx.array]:
    """The questions, keys and values of a linear attention, from its projections and the last tokens before them."""
    requests, tokens, _channels = qkv.shape
    key_heads, value_heads = heads
    return _launch(
        "prepare_attention", [past, qkv, conv, _number(eps)],
        {"HK": key_heads, "HV": value_heads, "W": width, "KS": conv.shape[1]},
        (32, 2 * key_heads + value_heads, requests * tokens),
        [(requests, tokens, count, width) for count in (key_heads, key_heads, value_heads)],
    )


def recurrence(
    qkv: list[mx.array], a: mx.array, b: mx.array, rates: mx.array, bias: mx.array, state: mx.array,
    lower_bound: float | None,
) -> Any:
    """The answers and the last state. One program is faster than the engine's for the most usual keys."""
    from mlx_lm.models.gated_delta import compute_g, gated_delta_update

    q, k, v = qkv
    requests, tokens, heads, width = v.shape
    if lower_bound is not None or a.ndim != 3 or q.shape[-1] != 128 or width % metal.BLOCK_ROWS:
        return gated_delta_update(q, k, v, a, b, rates, bias, state, lower_bound=lower_bound)
    kept = compute_g(rates, a, bias).astype(mx.float32)
    answers = _program("recurrence")(
        inputs=[q, k, v, kept, mx.sigmoid(b.astype(mx.float32)), state, tokens],
        template=[("InT", q.dtype), ("Dk", 128), ("Dv", width), ("Hk", q.shape[2]), ("Hv", heads)],
        grid=(metal.THREADS * (width // metal.BLOCK_ROWS), heads, requests), threadgroup=(metal.THREADS, 1, 1),
        output_shapes=[v.shape, state.shape], output_dtypes=[q.dtype, mx.float32],
    )
    return answers


def finish_attention(x: mx.array, gate: mx.array, weight: mx.array, eps: float, has_silu: bool) -> mx.array:
    width = x.shape[-1]
    return _launch(
        "finish_attention", [x, gate, weight, _number(eps)], {"W": width, "SILU": has_silu}, (32, x.size // width, 1),
        [(*x.shape[:2], x.shape[2] * width)],
    )[0]
