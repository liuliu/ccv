#include "AttentionR1Descriptor.hpp"
#include <algorithm>
#include "AttentionR1Kernel.hpp"
#include "../ccv_nnc_mfa_error.hpp"
#include "../ccv_nnc_mfa_hash.hpp"

bool AttentionR1Descriptor::operator==(const AttentionR1Descriptor& rhs) const {
  return
      memoryPrecision == rhs.memoryPrecision &&
      (loadC || C == rhs.C) &&
      loadC == rhs.loadC &&
      Hq == rhs.Hq &&
      Hk == rhs.Hk &&
      D == rhs.D && R == rhs.R && isCausal == rhs.isCausal &&
      scale == rhs.scale &&
      attentionSinks == rhs.attentionSinks &&
      sinksPerQuery == rhs.sinksPerQuery &&
      relativeBiasExtent == rhs.relativeBiasExtent &&
      slidingWindow == rhs.slidingWindow &&
      masked == rhs.masked &&
      simdgroups == rhs.simdgroups && headsPerSIMD == rhs.headsPerSIMD &&
      rowsPerSIMD == rhs.rowsPerSIMD &&
      reductionSIMDGroups == rhs.reductionSIMDGroups &&
      workgroups == rhs.workgroups &&
      mode == rhs.mode;
}

AttentionR1Descriptor AttentionR1Descriptor::select(
    GEMMOperandPrecision memoryPrecision,
    uint32_t C,
    uint32_t Hq,
    uint32_t Hk,
    uint32_t D,
    float scale,
    bool loadC,
    bool attentionSinks,
    uint32_t R,
    bool isCausal,
    uint32_t batchDimension,
    uint32_t coreCount,
    bool allowRowSplitting) noexcept
{
  AttentionR1Descriptor descriptor;
  descriptor.memoryPrecision = memoryPrecision;
  descriptor.Hq = Hq;
  descriptor.Hk = Hk;
  descriptor.D = D;
  descriptor.scale = scale;
  descriptor.loadC = loadC;
  descriptor.attentionSinks = attentionSinks;

  // Put related GQA heads together so their KV reads share the same cache
  // lines, without a cross-SIMD merge.
  // Keep the group at most 128 threads for each group of rows so a large GQA ratio
  // does not force all of its queries into one large scheduling unit.
  const uint32_t gqa = Hq / Hk;
  uint32_t headsPerGroup = 1;
  for (uint32_t h = 2; h <= 4 && h <= gqa; ++h)
    if (gqa % h == 0)
      headsPerGroup = h;
  // Pair D=128 heads that share K/V. Each lane then holds the same number
  // of query and accumulator elements as one D=256 head. This bounds the
  // register footprint while halving K/V loads for each pair.
  descriptor.headsPerSIMD = D == 128 && headsPerGroup % 2 == 0 ? 2 : 1;
  descriptor.headsPerGroup = headsPerGroup;
  // For causal verification, use the same reduction as decoding each query
  // separately. Adjacent queries can share a dispatch until the reduction changes.
  const bool matchDecode = allowRowSplitting && isCausal && C >= R;
  const uint32_t reductionRows = matchDecode ? 1 : R;
  const uint64_t groupsPerPartition = uint64_t(batchDimension) * (Hq / headsPerGroup);
  const uint32_t cores = coreCount ? coreCount : 32;
  // Pairing halves the SIMD count in a workgroup; supply more workgroups
  // to retain the same number of independent SIMD streams per core.
  const uint32_t targetGroups = cores * 4 * descriptor.headsPerSIMD;
  // Each SIMD owns complete query heads, so eight KV rows already amortize
  // their query loads. More batches/heads reduce the occupancy split budget.
  // Once the GPU has work, long traversals can still be limited by their
  // serial softmax loop. Balance that loop against the partial-buffer merge
  // with a square-root split budget. More query rows occupy more SIMD groups
  // within a workgroup; more independent batches/heads require fewer splits.
  // Bound a paired SIMD to 256 head/row steps. With fewer independent
  // queries than cores, also shorten a single head's recurrence to 128 rows:
  // extra KV splits reduce its serial latency. This traversal limit does not
  // decrease with batch size and can dominate the other split budgets. Scratch
  // stores D+2 floats per query/head/partition, capped at 1024 partitions.
  const uint64_t independentQueries = uint64_t(batchDimension) * reductionRows * Hq;
  const uint32_t rowsPerPartition = descriptor.headsPerSIMD == 2 || independentQueries < cores ? 128 : 256;
  for (uint32_t rows = reductionRows; rows <= R; ++rows) {
    const uint32_t columns = C - (R - rows);
    uint32_t workgroups = 1;
    // Share short KV traversals among 16 SIMD streams per query/head. Allow
    // up to sixteen rows per stream when at most two workgroups per core run.
    const bool cooperative = columns >= 8 && columns <= 16 * 16 &&
        (columns <= 16 * 4 || independentQueries <= uint64_t(cores) * 2);
    if (!cooperative) {
      if (reductionRows > 1) {
        // A SIMD group's rows share each key it reads, so a traversal costs little next to merging
        // R * Hq partial outputs for each partition: at least 64 partitions, of at most 640 keys.
        // On M5 Ultra, 8 rows of 48 heads over 8: 1,024 partitions took 1.6-2.4x as long at 8K-32K.
        while (workgroups < 1024 && workgroups * 16 < columns &&
            (workgroups < 64 || uint64_t(workgroups) * 640 < columns))
          workgroups *= 2;
      } else {
        const uint64_t traversalWork = uint64_t(columns) * cores * descriptor.headsPerSIMD;
        while (workgroups < 1024 && workgroups <= columns / 16 &&
            (groupsPerPartition * workgroups < targetGroups ||
             uint64_t(columns) > uint64_t(rowsPerPartition) * workgroups ||
             4ull * workgroups * workgroups * batchDimension * Hq < traversalWork))
          workgroups *= 2;
      }
    }
    const Mode mode = cooperative ? Mode::cooperative : workgroups == 1 ? Mode::direct : Mode::splitReduce;
    if (rows > reductionRows && (descriptor.mode != mode || descriptor.workgroups != workgroups))
      break;
    descriptor.C = columns;
    descriptor.R = rows;
    descriptor.mode = mode;
    descriptor.workgroups = workgroups;
  }
  descriptor.isCausal = isCausal && descriptor.R > 1;
  if (descriptor.mode == Mode::cooperative) {
    // The cooperative merge reads one SIMD group's statistics per lane, so SIMDGroups <= 32.
    descriptor.simdgroups = 16;
    descriptor.headsPerSIMD = 1;
    descriptor.rowsPerSIMD = 1;
    descriptor.reductionSIMDGroups = 1;
    return descriptor;
  }
  // A SIMD group holds up to four D=128 queries or two D=256 ones, rows as well as heads, and
  // reads each key and value once for all of them. Rows split evenly over the fewest groups.
  const uint32_t maxRowsPerSIMD = std::max(1u, (D == 128 ? 4u : 2u) / descriptor.headsPerSIMD);
  const uint32_t rowGroups = (descriptor.R + maxRowsPerSIMD - 1) / maxRowsPerSIMD;
  descriptor.rowsPerSIMD = (descriptor.R + rowGroups - 1) / rowGroups;
  // Four queries per SIMD switch to scattered keys in AttentionR1Kernel.
  // Preserve decode's contiguous key order while still sharing KV loads.
  if (matchDecode && descriptor.rowsPerSIMD * descriptor.headsPerSIMD == 4)
    descriptor.rowsPerSIMD /= 2;
  descriptor.simdgroups = headsPerGroup / descriptor.headsPerSIMD *
      ((descriptor.R + descriptor.rowsPerSIMD - 1) / descriptor.rowsPerSIMD);
  // Spread the vector merge across SIMD groups, retaining at least four
  // partials per SIMD when possible. Large splits amortize a wider reduction;
  // otherwise bound its shared memory at 16 KiB for D=256.
  const uint32_t reductionLimit = descriptor.workgroups >= 512 ? 32 : 16;
  descriptor.reductionSIMDGroups = std::min(reductionLimit, std::max(4u, descriptor.workgroups / 4));
  return descriptor;
}

std::size_t std::hash<AttentionR1Descriptor>::operator()(const AttentionR1Descriptor& hash) const noexcept {
  using namespace ccv::nnc::mfa::hash;
  std::size_t seed = 0;
  seed = combine_64(seed, pack_64(simd::uint2 { (unsigned int)hash.memoryPrecision.value, (unsigned int)hash.mode }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.loadC ? 0 : hash.C, hash.D }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.Hq, hash.Hk }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.simdgroups, hash.workgroups }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.R, hash.reductionSIMDGroups }));
  seed = combine_32(seed, hash.headsPerSIMD);
  seed = combine_32(seed, hash.rowsPerSIMD);
  seed = combine_32(seed, hash.isCausal ? 1 : 0);
  seed = combine_32(seed, hash.loadC ? 1 : 0);
  seed = combine_32(seed, (hash.attentionSinks ? 1 : 0) | (hash.sinksPerQuery ? 2 : 0));
  seed = combine_32(seed, hash.relativeBiasExtent);
  seed = combine_32(seed, hash.slidingWindow);
  seed = combine_32(seed, hash.masked ? 1 : 0);
  seed = combine_32(seed, uint32_t(std::hash<float>{}(hash.scale)));
  return seed;
}

std::pair<AttentionR1KernelDescriptor, PipelineValue<AttentionR1Kernel>*> AttentionR1Descriptor::findKernel(
    MTL::Device* const device,
    const DeviceProperties& dprops,
    NS::Array* const binaryArchivesToRead,
    MTL::BinaryArchive* const binaryArchiveToWrite,
    const std::string& pathToWrite,
    std::unordered_map<AttentionR1KernelDescriptor, std::unique_ptr<AttentionR1Kernel>> *const libraryCache) const noexcept
{
  (void)dprops;
  (void)binaryArchivesToRead;
  (void)binaryArchiveToWrite;
  (void)pathToWrite;

  auto createKernel =
  [=](AttentionR1KernelDescriptor descriptor) -> AttentionR1Kernel* {
    auto iterator = libraryCache->find(descriptor);
    if (iterator != libraryCache->end()) {
      return iterator->second.get();
    }
    AttentionR1Kernel* kernel = new AttentionR1Kernel(descriptor, device);
    (*libraryCache)[descriptor] = std::unique_ptr<AttentionR1Kernel>(kernel);
    return kernel;
  };

  AttentionR1KernelDescriptor kernelDesc;
  kernelDesc.memoryPrecision = memoryPrecision;
  kernelDesc.loadC = loadC;
  kernelDesc.attentionSinks = attentionSinks;
  kernelDesc.sinksPerQuery = sinksPerQuery;
  kernelDesc.relativeBias = relativeBiasExtent > 0;
  kernelDesc.masked = masked;

  auto createPipeline =
  [=](MTL::Library* library, const char* functionNameString) -> MTL::ComputePipelineState* {
    auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    if (!loadC) {
      constants->setConstantValue(&C, MTL::DataTypeUInt, NS::UInteger(0));
    }
    constants->setConstantValue(&Hq, MTL::DataTypeUInt, NS::UInteger(1));
    constants->setConstantValue(&Hk, MTL::DataTypeUInt, NS::UInteger(2));
    constants->setConstantValue(&D, MTL::DataTypeUInt, NS::UInteger(3));
    constants->setConstantValue(&simdgroups, MTL::DataTypeUInt, NS::UInteger(4));
    constants->setConstantValue(&workgroups, MTL::DataTypeUInt, NS::UInteger(5));
    constants->setConstantValue(&R, MTL::DataTypeUInt, NS::UInteger(7));
    constants->setConstantValue(&isCausal, MTL::DataTypeBool, NS::UInteger(8));
    constants->setConstantValue(&reductionSIMDGroups, MTL::DataTypeUInt, NS::UInteger(9));
    constants->setConstantValue(&headsPerSIMD, MTL::DataTypeUInt, NS::UInteger(10));
    if (relativeBiasExtent > 0)
      constants->setConstantValue(&relativeBiasExtent, MTL::DataTypeUInt, NS::UInteger(11));
    constants->setConstantValue(&slidingWindow, MTL::DataTypeUInt, NS::UInteger(12));
    constants->setConstantValue(&rowsPerSIMD, MTL::DataTypeUInt, NS::UInteger(13));
    float scale = this->scale;
    constants->setConstantValue(&scale, MTL::DataTypeFloat, NS::UInteger(6));

    auto functionName = NS::String::string(functionNameString, NS::UTF8StringEncoding);
    NS::Error* error = nil;
    auto function = NS::TransferPtr(library->newFunction(functionName, constants.get(), &error));
    CCV_NNC_MFA_CHECK_ERROR(error);
    auto pipeline = device->newComputePipelineState(function.get(), &error);
    CCV_NNC_MFA_CHECK_ERROR(error);
    return pipeline;
  };

  AttentionR1Kernel* kernel = createKernel(kernelDesc);
  PipelineValue<AttentionR1Kernel>* output = new PipelineValue<AttentionR1Kernel>;
  output->kernel = kernel;
  if (mode == Mode::cooperative) {
    output->pipeline = NS::TransferPtr(createPipeline(kernel->library.get(), "attention_r1_cooperative"));
  } else if (mode == Mode::direct) {
    output->pipeline = NS::TransferPtr(createPipeline(kernel->library.get(), "attention_r1_direct"));
  } else {
    output->pipeline = NS::TransferPtr(createPipeline(kernel->library.get(), "attention_r1_split_partials"));
    output->second = NS::TransferPtr(createPipeline(kernel->library.get(), "attention_r1_split_reduce"));
  }
  return std::make_pair(kernelDesc, output);
}
