#include "RMSNormGatedKernel.hpp"
#include "../ccv_nnc_mfa.hpp"

#include <iomanip>
#include <limits>
#include <sstream>
#include <string>

namespace {

std::string high_precision_to_string(const float value)
{
  std::ostringstream oss;
  oss << std::setprecision(std::numeric_limits<float>::max_digits10) << value;
  return oss.str();
}

}

RMSNormGatedKernel::RMSNormGatedKernel(RMSNormGatedKernelDescriptor descriptor, MTL::Device* const device) {
  epsilon = descriptor.epsilon;
  aPrecision = descriptor.aPrecision;
  gatePrecision = descriptor.gatePrecision;
  scalePrecision = descriptor.scalePrecision;
  columnCount = descriptor.columnCount;
  sigmoidGate = descriptor.sigmoidGate;
  gateGroupRows = descriptor.gateGroupRows;
  gateGroupStride = descriptor.gateGroupStride;

  threadgroupMemoryAllocation = createThreadgroupMemoryAllocation();
  groupSize = MTL::Size(columnCount <= 384 ? 128 : 256, 1, 1);

  source = createSource();

  auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
  NS::Error* error = nil;
  library = NS::TransferPtr(device->newLibrary(string, nil, &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
}

unsigned short RMSNormGatedKernel::createThreadgroupMemoryAllocation() const noexcept {
  return 0;
}

std::string RMSNormGatedKernel::createSource() const noexcept {
  std::string shader = createConstants() + "\n";
  shader += R"(
#include <metal_stdlib>
using namespace metal;

constant bool NormAfterGate [[function_constant(0)]];
constant uint ScaleRows [[function_constant(1)]];

inline float stable_sigmoid(float z)
{
  const float tail = precise::divide(1.0f, 1.0f + precise::exp(abs(z)));
  const float positive = step(0.0f, z);
  return tail + positive * (1.0f - 2.0f * tail);
}

kernel void rmsnorm_gated(
  device realA *source [[buffer(0)]],
  device realGate *gate [[buffer(1)]],
  device realScale *scale [[buffer(2)]],
  device realA *destination [[buffer(3)]],

  uint3 tgid [[threadgroup_position_in_grid]],
  ushort sidx [[simdgroup_index_in_threadgroup]],
  ushort simd_lane [[thread_index_in_simdgroup]],
  uint lid [[thread_index_in_threadgroup]]
) {
  source += tgid.x * ColumnCount;
  gate += (tgid.x / GateGroupRows) * GateGroupStride + (tgid.x % GateGroupRows) * ColumnCount;
  destination += tgid.x * ColumnCount;
  scale += (tgid.x % ScaleRows) * ColumnCount;

  if (NormAfterGate) {
    // One SIMD group per head. A strided gate can stay in the input projection.
    float values[(ColumnCount + 31) / 32];
    float squares = 0;
    for (uint i = simd_lane; i < ColumnCount; i += 32) {
      const float z = float(gate[i]);
      const float value = float(source[i]) * (SigmoidGate ? stable_sigmoid(z) : z * stable_sigmoid(z));
      values[i / 32] = value;
      squares += value * value;
    }
    const float inv = rsqrt(simd_sum(squares) / float(ColumnCount) + Epsilon);
    for (uint i = simd_lane; i < ColumnCount; i += 32)
      destination[i] = realA(values[i / 32] * inv * float(scale[i]));
    return;
  }
  float variance = 0;
  for (uint i = lid; i < ColumnCount; i += ThreadgroupSize) {
    const float x = float(source[i]);
    variance += x * x;
  }
  threadgroup float partials[ThreadgroupSize / 32];
  const float simd_variance = simd_sum(variance);
  if (simd_lane == 0) {
    partials[sidx] = simd_variance;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sidx == 0) {
    variance = simd_lane < (ThreadgroupSize / 32) ? partials[simd_lane] : 0;
    variance = quad_sum(variance);
    if (ThreadgroupSize >= 256) {
      variance += simd_shuffle_xor(variance, 4);
    }
    if (simd_lane == 0) {
      partials[0] = rsqrt(variance / float(ColumnCount) + Epsilon);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_std = partials[0];

  for (uint i = lid; i < ColumnCount; i += ThreadgroupSize) {
    const float x = float(source[i]);
    const float z = float(gate[i]);
    const float gated = SigmoidGate ? stable_sigmoid(z) : z * stable_sigmoid(z);
    const float result = x * inv_std * float(scale[i]) * gated;
    destination[i] = realA(result);
  }
}
  )";
  return shader;
}

std::string RMSNormGatedKernel::createConstants() const noexcept {
  std::string defines = "";
  if (aPrecision == GEMMOperandPrecision::FP32) {
    defines += "typedef float realA;";
  } else if (aPrecision == GEMMOperandPrecision::BF16) {
    defines += "typedef bfloat realA;";
  } else {
    defines += "typedef half realA;";
  }
  defines += "\n";
  if (gatePrecision == GEMMOperandPrecision::FP32) {
    defines += "typedef float realGate;";
  } else if (gatePrecision == GEMMOperandPrecision::BF16) {
    defines += "typedef bfloat realGate;";
  } else {
    defines += "typedef half realGate;";
  }
  defines += "\n";
  if (scalePrecision == GEMMOperandPrecision::FP32) {
    defines += "typedef float realScale;";
  } else if (scalePrecision == GEMMOperandPrecision::BF16) {
    defines += "typedef bfloat realScale;";
  } else {
    defines += "typedef half realScale;";
  }
  defines += "\n";
  defines += "constant uint ColumnCount = ";
  defines += std::to_string(columnCount) + ";";
  defines += "\n";
  defines += "constant float Epsilon = ";
  defines += high_precision_to_string(epsilon) + ";";
  defines += "\n";
  defines += "constant bool SigmoidGate = ";
  defines += sigmoidGate ? "true;" : "false;";
  defines += "\n";
  defines += "constant ushort ThreadgroupSize = ";
  defines += std::to_string(groupSize.width) + ";";
  defines += "\n";
  // The gate's rows come in groups of GateGroupRows packed rows, GateGroupStride elements apart.
  defines += "constant uint GateGroupRows = ";
  defines += std::to_string(gateGroupRows) + ";";
  defines += "\n";
  defines += "constant uint GateGroupStride = ";
  defines += std::to_string(gateGroupStride) + ";";
  defines += "\n";
  return defines;
}
