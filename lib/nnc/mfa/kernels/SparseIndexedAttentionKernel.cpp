#include "SparseIndexedAttentionKernel.hpp"
#include "CodeWriter.hpp"
#include "../ccv_nnc_mfa.hpp"

uint32_t SparseIndexedAttentionKernel::threadgroupMemoryAllocation() const noexcept {
  const uint32_t allocation = rowsPerBlock * maxHeadDimension * (uint32_t)memoryPrecision.size() + (rowsPerBlock + 2) * sizeof(uint32_t);
  return (allocation + 15) & ~15;
}

MTL::Size SparseIndexedAttentionKernel::threadgroupSize() const noexcept {
  return MTL::Size(threadsPerThreadgroup, 1, 1);
}

MTL::Size SparseIndexedAttentionKernel::threadgroupsPerGrid(uint32_t T, uint32_t H, uint32_t kvGroup) const noexcept {
  // A threadgroup's heads share one key-value head, whose rows it stages.
  return MTL::Size(H / kvGroup * ((kvGroup + simdGroupsPerThreadgroup - 1) / simdGroupsPerThreadgroup), T, 1);
}

SparseIndexedAttentionKernel::SparseIndexedAttentionKernel(SparseIndexedAttentionKernelDescriptor descriptor, MTL::Device *const device) {
  memoryPrecision = descriptor.memoryPrecision;
  attentionSinks = descriptor.attentionSinks;
  loadRows = descriptor.loadRows;
  loadM = descriptor.loadM;
  loadK = descriptor.loadK;
  source = createSource();
  auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
  NS::Error* error = nil;
  library = NS::TransferPtr(device->newLibrary(string, nil, &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
}

std::string SparseIndexedAttentionKernel::createSource() const noexcept {
  CodeWriter source;
  source.SetValue("T_FUNCTION_CONSTANT", loadM ? "" : "constant uint T [[function_constant(0)]];\n");
  source.SetValue("K_FUNCTION_CONSTANT", loadK ? "" : "constant uint K [[function_constant(5)]];\n");
  source.SetValue("REAL", memoryPrecision.name());
  source.SetValue("THREADS", std::to_string(threadsPerThreadgroup));
  source.SetValue("SIMD_GROUPS", std::to_string(simdGroupsPerThreadgroup));
  source.SetValue("MAX_HEAD_DIMENSION", std::to_string(maxHeadDimension));
  source.SetValue("VALUES_PER_LANE", std::to_string(valuesPerLane));
  source.SetValue("ROWS_PER_BLOCK", std::to_string(rowsPerBlock));
  source += R"(
#include <metal_stdlib>

using namespace metal;

typedef {{REAL}} real;

{{T_FUNCTION_CONSTANT}}\)";
  if (!loadRows) {
    source += R"(
constant uint DenseRows [[function_constant(1)]];
constant uint SparseRows [[function_constant(2)]];\)";
  }
  source += R"(
constant uint H [[function_constant(3)]];
constant uint D [[function_constant(4)]];
{{K_FUNCTION_CONSTANT}}constant bool IsCausal [[function_constant(6)]];
constant uint SinkHeadStride [[function_constant(7)]];
constant float Scale [[function_constant(8)]];
constant uint SlidingWindow [[function_constant(9)]];
constant uint BlockSize [[function_constant(10)]];
// The values' width and where rows sit; see ccv_nnc_mfa_sparse_indexed_attention_params_t.
constant uint Dv [[function_constant(11)]];
constant uint ValueOffset [[function_constant(12)]];
constant uint RowStride [[function_constant(13)]];
constant uint KVGroup [[function_constant(14)]];
constant uint KVHeadStride [[function_constant(15)]];
// Staged rows hold the keys and the values.
constant uint RowWidth = D > ValueOffset + Dv ? D : ValueOffset + Dv;

// Blocked sparse indices: virtual entry i reads block indices[i / BlockSize].
inline int sparse_row(device const int* row_indices, uint i) {
  if (BlockSize <= 1) {
    return row_indices[i];
  }
  const int base = row_indices[i / BlockSize];
  return base < 0 ? base : base * int(BlockSize) + int(i % BlockSize);
}

constant float Log2E = 1.442695041f;
constant float ScaleLog2E = Scale * Log2E;

kernel void sparse_indexed_attention(
  device const real* q [[buffer(0)]],
  device const real* dense_kv [[buffer(1)]],
  device const real* sparse_kv [[buffer(2)]],
  device const int* indices [[buffer(3)]],
)";
  if (attentionSinks) {
    source += R"(
  device const real* sinks [[buffer(4)]],
)";
  }
  source += R"(
  device real* out [[buffer(5)]],\)";
  if (loadRows || loadM || loadK) {
    source += R"(
  constant uint4& runtime_rows [[buffer(6)]],\)";
  }
  source += R"(
  threadgroup uchar* scratch [[threadgroup(0)]],
  ushort tid [[thread_index_in_threadgroup]],
  ushort lane [[thread_index_in_simdgroup]],
  ushort sg [[simdgroup_index_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]]
) {\)";
  if (loadM)
    source += "  const uniform<uint> T = make_uniform(runtime_rows.z);\n";
  if (loadK)
    source += "  const uniform<uint> K = make_uniform(runtime_rows.w);\n";
  if (loadRows) {
    source += R"(
  const uniform<uint> DenseRows = make_uniform(runtime_rows.x);
  const uniform<uint> SparseRows = make_uniform(runtime_rows.y);\)";
  }
  source += R"(
  threadgroup real* kv_shared = (threadgroup real*)scratch;
  const uint head_tiles = (KVGroup + {{SIMD_GROUPS}}u - 1) / {{SIMD_GROUPS}}u;
  const uint kv_head = tgid.x / head_tiles;
  const uint group_head = (tgid.x - kv_head * head_tiles) * {{SIMD_GROUPS}}u + uint(sg);
  const uint h = kv_head * KVGroup + group_head;
  const uint t = tgid.y;
  const bool active = group_head < KVGroup && t < T && RowWidth <= {{MAX_HEAD_DIMENSION}}u;
  const uint q_base = (t * H + h) * D;
  const uint out_base = (t * H + h) * Dv;
  device const real* dense_rows_kv = dense_kv + kv_head * KVHeadStride;
  device const real* sparse_rows_kv = sparse_kv + kv_head * KVHeadStride;

  float qv[{{VALUES_PER_LANE}}];
  float acc[{{VALUES_PER_LANE}}];
  for (uint i = 0; i < {{VALUES_PER_LANE}}u; ++i) {
    const uint d = uint(lane) + i * 32u;
    qv[i] = (active && d < D) ? float(q[q_base + d]) : 0;
    acc[i] = 0;
  }
  float row_m = -INFINITY;
  float row_s = 0;

  uint dense_start = 0;
  uint dense_end = DenseRows;
  if (IsCausal) {
    int visible = int(DenseRows) - int(T) + int(t) + 1;
    visible = max(visible, 0);
    visible = min(visible, int(DenseRows));
    dense_end = uint(visible);
    if (SlidingWindow > 0 && dense_end > SlidingWindow) {
      dense_start = dense_end - SlidingWindow;
    }
    if (BlockSize > 1) {
      dense_start = dense_end / BlockSize * BlockSize;
    }
  }
  for (uint row0 = dense_start; row0 < dense_end; row0 += {{ROWS_PER_BLOCK}}u) {
    const uint rows = min({{ROWS_PER_BLOCK}}u, dense_end - row0);
    for (uint off = uint(tid); off < rows * RowWidth; off += {{THREADS}}u) {
      const uint row = off / RowWidth;
      const uint d = off - row * RowWidth;
      kv_shared[off] = dense_rows_kv[(row0 + row) * RowStride + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
      for (uint row = 0; row < rows; ++row) {
        float dot = 0;
        for (uint i = 0; i < {{VALUES_PER_LANE}}u; ++i) {
          const uint d = uint(lane) + i * 32u;
          if (d < D) {
            dot += qv[i] * float(kv_shared[row * RowWidth + d]);
          }
        }
        const float score = simd_sum(dot) * ScaleLog2E;
        const float new_m = max(row_m, score);
        const float old_scale = fast::exp2(row_m - new_m);
        const float row_scale = fast::exp2(score - new_m);
        for (uint i = 0; i < {{VALUES_PER_LANE}}u; ++i) {
          const uint d = uint(lane) + i * 32u;
          if (d < Dv) {
            acc[i] = acc[i] * old_scale + float(kv_shared[row * RowWidth + ValueOffset + d]) * row_scale;
          }
        }
        row_s = row_s * old_scale + row_scale;
        row_m = new_m;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint sparse_count = K * BlockSize;
  for (uint i0 = 0; i0 < sparse_count; i0 += {{ROWS_PER_BLOCK}}u) {
    threadgroup int* row_ids = (threadgroup int*)(scratch + {{ROWS_PER_BLOCK}}u * {{MAX_HEAD_DIMENSION}}u * sizeof(real));
    threadgroup uint* row_count = (threadgroup uint*)(row_ids + {{ROWS_PER_BLOCK}}u);
    threadgroup uint* stop_flag = row_count + 1;
    if (tid == 0) {
      uint rows = 0;
      uint stop = 0;
      for (uint i = 0; i < {{ROWS_PER_BLOCK}}u && i0 + i < sparse_count; ++i) {
        const int index = sparse_row(indices + t * K, i0 + i);
        if (index < 0 || uint(index) >= SparseRows) {
          stop = 1;
          break;
        }
        row_ids[rows++] = index;
      }
      row_count[0] = rows;
      stop_flag[0] = stop;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rows = row_count[0];
    const uniform<uint> stop = make_uniform(stop_flag[0]);
    for (uint off = uint(tid); off < rows * RowWidth; off += {{THREADS}}u) {
      const uint row = off / RowWidth;
      const uint d = off - row * RowWidth;
      kv_shared[off] = sparse_rows_kv[uint(row_ids[row]) * RowStride + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
      for (uint row = 0; row < rows; ++row) {
        float dot = 0;
        for (uint i = 0; i < {{VALUES_PER_LANE}}u; ++i) {
          const uint d = uint(lane) + i * 32u;
          if (d < D) {
            dot += qv[i] * float(kv_shared[row * RowWidth + d]);
          }
        }
        const float score = simd_sum(dot) * ScaleLog2E;
        const float new_m = max(row_m, score);
        const float old_scale = fast::exp2(row_m - new_m);
        const float row_scale = fast::exp2(score - new_m);
        for (uint i = 0; i < {{VALUES_PER_LANE}}u; ++i) {
          const uint d = uint(lane) + i * 32u;
          if (d < Dv) {
            acc[i] = acc[i] * old_scale + float(kv_shared[row * RowWidth + ValueOffset + d]) * row_scale;
          }
        }
        row_s = row_s * old_scale + row_scale;
        row_m = new_m;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (stop != 0) {
      break;
    }
  }
)";
  if (attentionSinks) {
    source += R"(
  if (active) {
    const float score = float(sinks[h * SinkHeadStride]) * Log2E;
    const float new_m = max(row_m, score);
    const float old_scale = fast::exp2(row_m - new_m);
    const float row_scale = fast::exp2(score - new_m);
    for (uint i = 0; i < {{VALUES_PER_LANE}}u; ++i) {
      acc[i] *= old_scale;
    }
    row_s = row_s * old_scale + row_scale;
  }
)";
  }
  source += R"(
  if (active) {
    const float inv_s = row_s == 0 ? 0 : fast::divide(1.0f, row_s);
    for (uint i = 0; i < {{VALUES_PER_LANE}}u; ++i) {
      const uint d = uint(lane) + i * 32u;
      if (d < Dv) {
        out[out_base + d] = (real)(acc[i] * inv_s);
      }
    }
  }
}
)";
  return source.ToString();
}
