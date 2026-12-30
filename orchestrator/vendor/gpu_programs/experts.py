# SPDX-License-Identifier: Apache-2.0
#
# Origin and authors: NOTICE, in this folder. Changed for Nadir-MLX: the gate and the up weights are read
# from two arrays, and the programs fit the experts of every family, with or without constants and a shared
# expert. The Python around them is Nadir's.
"""Metal programs for the experts of a layer, for a few tokens.

The arithmetic follows ``mlx/backend/metal/kernels/quantized.h``.
MLX is Copyright © 2023 Apple Inc., under the MIT License: its text is in ``hyper_connections.py``.
"""

import re

HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int GS = __GS__;
constant constexpr int FAST = __FAST__;
constant constexpr bool IS_FLOAT = __IS_FLOAT__;  // MXFP4: each weight is a tiny float, and a group has a power of 2.
constant constexpr int PACK_FACTOR =
    (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
constant constexpr int BYTES_PER_PACK =
    ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
constant constexpr int PACKS_PER_THREAD = (FAST && BITS > 2) ? 2 : 1;
constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;

template <typename T>
inline float load_vector(const device T* x, thread float* x_thread) {
  float sum = 0;
  if (IS_FLOAT) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      x_thread[i] = x[i];
    }
  } else if (BITS == 2) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}

template <typename T>
inline float load_vector_safe(const device T* x, thread float* x_thread, int N) {
  float sum = 0;
  if (IS_FLOAT) {
    for (int i = 0; i < N; i++) {
      x_thread[i] = x[i];
    }
  } else if (BITS == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  for (int i = N; i < VALUES_PER_THREAD; i++) {
    x_thread[i] = 0;
  }
  return sum;
}

inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0;
  if (IS_FLOAT) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      // The three bits of the number, then its sign, at their place in a 16-bit float: 2^14 times too small.
      const ushort4 bits = ushort4(ws[i]) >> ushort4(0, 4, 8, 12);
      const half4 values = as_type<half4>(ushort4(((bits & 7) << 9) | ((bits & 8) << 12))) * 16384.0h;
      accum += x_thread[4 * i] * float(values.x);
      accum += x_thread[4 * i + 1] * float(values.y);
      accum += x_thread[4 * i + 2] * float(values.z);
      accum += x_thread[4 * i + 3] * float(values.w);
    }
    return scale * accum;
  } else if (BITS == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  } else if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}

template <typename S>
inline float number(S value) {
  return float(value);
}

// The power of 2 of a group, written as the exponent of a float.
template <>
inline float number(uint8_t value) {
  return as_type<float>(value == 0 ? 0x400000u : uint(value) << 23);
}

template <typename T, int K, int NA, int NB, typename S>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa,
    const device S* sa,
    const device S* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device S* sb,
    const device S* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  constexpr int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = K / GS;
  const int lane_w = int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  wa += row_a * in_vec_size_w + lane_w;
  sa += row_a * in_vec_size_g + lane_g;
  ba += row_a * in_vec_size_g + lane_g;
  wb += row_b * in_vec_size_w + lane_w;
  sb += row_b * in_vec_size_g + lane_g;
  bb += row_b * in_vec_size_g + lane_g;
  x += int(simd_lid) * VALUES_PER_THREAD;

  float x_thread[VALUES_PER_THREAD];
  for (int row = 0; row < NA + NB; row++) {
    result[row] = 0;
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    float sum = load_vector<T>(x, x_thread);
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
      float s = number((a ? sa : sb)[r * in_vec_size_g]);
      float b = number((a ? ba : bb)[r * in_vec_size_g]);
      result[row] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
    }
    wa += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    wb += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sa += BLOCK_SIZE / GS;
    ba += BLOCK_SIZE / GS;
    sb += BLOCK_SIZE / GS;
    bb += BLOCK_SIZE / GS;
    x += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      float sum = load_vector_safe<T>(x, x_thread, remaining);
      for (int row = 0; row < NA + NB; row++) {
        const bool a = row < NA;
        const int r = a ? row : row - NA;
        const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
        float s = number((a ? sa : sb)[r * in_vec_size_g]);
        float b = number((a ? ba : bb)[r * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, b, sum, remaining);
      }
    }
  }
  for (int row = 0; row < NA + NB; row++) {
    result[row] = simd_sum(result[row]);
  }
}

// silu(gate) * up, each operation rounded to T as mlx does.
template <typename T>
inline T activated(T gate, T up) {
  T y = T(1 / (1 + metal::precise::exp(metal::abs(gate))));
  T s = (gate < 0) ? y : T(1 - y);
  return T(gate * s) * up;
}

// The one of gpt-oss.
template <typename T>
inline T clipped(T gate, T up) {
  gate = T(metal::min(float(gate), 7.0f));
  up = T(metal::clamp(float(up), -7.0f, 7.0f));
  return T(up + T(1)) * T(gate * T(1 / (1 + metal::exp(-1.702f * float(gate)))));
}
"""

# One threadgroup for ROWS results of one expert, for one token.
_GATE_AND_UP = r"""
    constexpr int ROWS = 2 * RPS;
    const int blocks = NI / ROWS;
    const int place = int(threadgroup_position_in_grid.y);
    const int route = place / blocks;
    const int row = (place % blocks) * ROWS + int(simdgroup_index_in_threadgroup) * RPS;
    const size_t start = size_t(experts[route]) * NI + row;
    float result[2 * RPS];
    qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)gate_w, gate_s, gate_b, start,
        (const device uint8_t*)up_w, up_s, up_b, start,
        x + (route / ROUTES) * K, thread_index_in_simdgroup, result);
    if (thread_index_in_simdgroup == 0) {
      for (int i = 0; i < RPS; i++) {
        const size_t to = size_t(route) * NI + row + i;
        const T gate_value = static_cast<T>(result[i])__PLUS_GATE__;
        const T up_value = static_cast<T>(result[i + RPS])__PLUS_UP__;
        __WRITE__
      }
    }
"""
GATE_AND_UP = _GATE_AND_UP.replace("__WRITE__", "y[to] = activated<T>(gate_value, up_value);")
# For the families with another activation than SwiGLU: the model computes it itself, from these two.
GATE_THEN_UP = _GATE_AND_UP.replace("__WRITE__", "gate[to] = gate_value; up[to] = up_value;")

DOWN = r"""
    constexpr int ROWS = 2 * RPS;
    const int blocks = N / ROWS;
    const int place = int(threadgroup_position_in_grid.y);
    const int route = place / blocks;
    const int row = (place % blocks) * ROWS + int(simdgroup_index_in_threadgroup) * RPS;
    const size_t start = size_t(experts[route]) * N + row;
    float result[RPS];
    qmv_rows<T, K, RPS, 0>(
        (const device uint8_t*)down_w, down_s, down_b, start,
        (const device uint8_t*)down_w, down_s, down_b, start,
        x + size_t(route) * K, thread_index_in_simdgroup, result);
    if (thread_index_in_simdgroup == 0) {
      for (int i = 0; i < RPS; i++) {
        y[size_t(route) * N + row + i] = static_cast<T>(result[i])__PLUS_DOWN__;
      }
    }
"""


# The scores of the experts for each token: one simdgroup for each, to use the whole GPU.
SCORE = r"""
    const int place = int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup);
    const int expert = place / TOKENS, token = place % TOKENS;
    const int lane = int(thread_index_in_simdgroup);
    const device auto* row = weight + size_t(expert) * K;
    const device auto* mine = x + token * K;
    float total = 0;
    for (int i = lane * 4; i < K; i += 128) {
      for (int j = 0; j < 4; j++) {
        total += float(row[i + j]) * float(mine[i + j]);
      }
    }
    total = simd_sum(total);
    if (lane == 0) {
      scores[token * NE + expert] = T(total);
    }
"""

# One simdgroup finds the best experts of a token. Among equal scores the last one wins, as in mlx.
CHOICE = r"""
template <typename T, int NE, int ROUTES>
struct Choice {
  enum : int { EACH = (NE + 31) / 32 };
  float all[EACH];
  float best[ROUTES];
  int experts[ROUTES];

  Choice(const device T* scores, int lane, int wanted) {
    float left[EACH];
    for (int i = 0; i < EACH; i++) {
      const int e = i * 32 + lane;
      left[i] = all[i] = e < NE ? float(scores[e]) : -INFINITY;
    }
    for (int j = 0; j < wanted; j++) {
      float mine = -INFINITY;
      int at = 0;
      for (int i = 0; i < EACH; i++) {
        if (left[i] >= mine) {
          mine = left[i];
          at = i;
        }
      }
      best[j] = simd_max(mine);
      experts[j] = simd_max(mine == best[j] ? at * 32 + lane : -1);
      if (experts[j] == at * 32 + lane) {
        left[at] = -INFINITY;
      }
    }
  }

  // The shares add up to 1 for the chosen experts, or for all of them.
  float total(bool only_chosen) {
    float sum = 0;
    if (only_chosen) {
      for (int j = 0; j < ROUTES; j++) {
        sum += metal::exp(best[j] - best[0]);
      }
      return sum;
    }
    for (int i = 0; i < EACH; i++) {
      sum += metal::exp(all[i] - best[0]);
    }
    return simd_sum(sum);
  }
};
"""

# For each token: the results of its experts, then those of the shared expert, then what opens the latter.
_BLOCK_START = r"""
    const int token = int(threadgroup_position_in_grid.y) % TOKENS;
    const int simd = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    constexpr int EACH = ROUTES * NI + SHARED * (NS + 1);
"""

_BLOCK_GATE_AND_UP = _BLOCK_START + r"""
    constexpr int ROWS = 2 * RPS;
    int block = int(threadgroup_position_in_grid.y) / TOKENS;
    float result[2 * RPS];
    const device T* mine = x + token * K;
    const device T* seen = scores + token * NE;
    int to = token * EACH;
    if (block == 0 && simd == 1) {
      Choice<T, NE, ROUTES> choice(seen, int(lane), ROUTES);
      const float sum = choice.total(ONLY_CHOSEN);
      if (int(lane) < ROUTES) {
        experts[token * ROUTES + lane] = uint(choice.experts[lane]);
        shares[token * ROUTES + lane] = metal::exp(choice.best[lane] - choice.best[0]) / sum;
      }
      return;
    }
    __SHARED__
    const int route = block / (NI / ROWS);
    const int row = (block % (NI / ROWS)) * ROWS + simd * RPS;
    const size_t start = size_t(Choice<T, NE, ROUTES>(seen, int(lane), route + 1).experts[route]) * NI + row;
    routed::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)gate_w, gate_s, gate_b, start,
        (const device uint8_t*)up_w, up_s, up_b, start, mine, lane, result);
    to += route * NI + row;
    if (lane == 0) {
      for (int i = 0; i < RPS; i++) {
        y[to + i] = routed::__ACTIVATED__<T>(T(result[i])__PLUS_GATE__, T(result[i + RPS])__PLUS_UP__);
      }
    }
"""

_SHARED_GATE_AND_UP = r"""
    if (block == 0) {
      opening::qmv_rows<T, K, 1, 0>(
          (const device uint8_t*)open_w, open_s, open_b, 0,
          (const device uint8_t*)open_w, open_s, open_b, 0, mine, lane, result);
      if (lane == 0) {
        y[to + ROUTES * NI + NS] = T(result[0]);
      }
      return;
    }
    block -= 1;
    if (block < NS / ROWS) {
      const int row = block * ROWS + simd * RPS;
      shared::qmv_rows<T, K, RPS, RPS>(
          (const device uint8_t*)shared_gate_w, shared_gate_s, shared_gate_b, row,
          (const device uint8_t*)shared_up_w, shared_up_s, shared_up_b, row, mine, lane, result);
      if (lane == 0) {
        for (int i = 0; i < RPS; i++) {
          y[to + ROUTES * NI + row + i] = shared::activated<T>(T(result[i]), T(result[i + RPS]));
        }
      }
      return;
    }
    block -= NS / ROWS;
"""

# Each simdgroup reads one expert; the first one adds them.
_BLOCK_DOWN = _BLOCK_START + r"""
    const int row = int(threadgroup_position_in_grid.y) / TOKENS * RPS;
    const device T* mine = x + token * EACH;
    threadgroup float parts[(ROUTES + SHARED) * RPS];
    float result[RPS];
    size_t start = 0;
    __SHARED__
    {
      start = size_t(experts[token * ROUTES + simd]) * N + row;
      routed::qmv_rows<T, NI, RPS, 0>(
          (const device uint8_t*)down_w, down_s, down_b, start,
          (const device uint8_t*)down_w, down_s, down_b, start, mine + simd * NI, lane, result);
    }
    if (lane == 0) {
      for (int i = 0; i < RPS; i++) {
        parts[simd * RPS + i] = simd < ROUTES ? result[i]__PLUS_DOWN__ : result[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && int(lane) < RPS) {
      float total = 0;
      for (int j = 0; j < ROUTES; j++) {
        total += parts[j * RPS + lane] * float(shares[token * ROUTES + j]);
      }
      __ADD__
      y[token * N + row + lane] = T(total);
    }
"""

_SHARED_DOWN = r"""
    if (simd == ROUTES) {
      shared::qmv_rows<T, NS, RPS, 0>(
          (const device uint8_t*)shared_down_w, shared_down_s, shared_down_b, row,
          (const device uint8_t*)shared_down_w, shared_down_s, shared_down_b, row, mine + ROUTES * NI, lane, result);
    } else
"""
_ADD_SHARED = "total += parts[ROUTES * RPS + lane] / (1 + metal::exp(-float(mine[ROUTES * NI + NS])));"


def gate_and_up(has_shared: bool, activation: str) -> str:
    """Some families (Qwen) have one more expert, that every token uses."""
    alone = "if (block == 0) { return; }\n    block -= 1;"
    return _BLOCK_GATE_AND_UP.replace("__SHARED__", _SHARED_GATE_AND_UP if has_shared else alone).replace("__ACTIVATED__", activation)


def down(has_shared: bool) -> str:
    return _BLOCK_DOWN.replace("__SHARED__", _SHARED_DOWN if has_shared else "").replace("__ADD__", _ADD_SHARED if has_shared else "")


def with_constants(source: str, are_there: bool, is_float: bool = False) -> str:
    """Some families (gpt-oss) add a constant to each result of an expert. MXFP4 has no offsets: nothing reads them."""
    for name in ("gate", "up", "down"):
        source = source.replace(f"__PLUS_{name.upper()}__", f" + {name}_c[start + i]" if are_there else "")
    return re.sub(r"\b(gate|up|down)_b\b", r"\1_s", source) if is_float else source


def in_namespaces(formats: dict[str, tuple[int, int, bool, bool]]) -> str:
    """The reading of several formats in one program."""
    return "\n".join(f"namespace {name} {{\n{header(*one)}\n}}" for name, one in formats.items())


def header(bits: int, group: int, fast: bool, is_float: bool = False) -> str:
    values = {"__BITS__": bits, "__GS__": group, "__FAST__": int(fast), "__IS_FLOAT__": str(is_float).lower()}
    return re.sub("|".join(values), lambda found: str(values[found[0]]), HEADER)
