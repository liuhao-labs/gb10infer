// Standalone feasibility benchmark for the text model's ordinary RMSNorm.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

// The two reducers come directly from ai_infra/projects/rmsnorm-one-barrier/sources/code.
#include "rmsnorm_float4.cuh"

namespace {
constexpr int width = 4096;
constexpr int threads = 256;
constexpr int pack_size = 8;
constexpr int packs_per_row = width / pack_size;
constexpr int packs_per_lane = packs_per_row / threads;
static_assert(packs_per_row % threads == 0);

struct alignas(16) Pack {
    __nv_bfloat16 items[pack_size];
};
static_assert(sizeof(Pack) == 16);

template <bool use_cub>
__global__ void normalize(const Pack* input, const Pack* weight, Pack* output) {
    const size_t row_start = size_t(blockIdx.x) * packs_per_row;
    Pack cached[packs_per_lane];
    float sum_squares = 0.f;
#pragma unroll
    for (int i = 0; i < packs_per_lane; ++i) {
        cached[i] = input[row_start + threadIdx.x + i * threads];
#pragma unroll
        for (int j = 0; j < pack_size; ++j) {
            float value = __bfloat162float(cached[i].items[j]);
            sum_squares = fmaf(value, value, sum_squares);
        }
    }
    float inv_rms;
    if constexpr (use_cub) {
        const float sum = block_sum_cub<threads>(sum_squares);
        __shared__ float shared_inv;
        if (threadIdx.x == 0) shared_inv = rsqrtf(sum / width + 1e-6f);
        __syncthreads();
        inv_rms = shared_inv;
    } else {
        __shared__ float partials[threads / 32];
        const float sum = block_sum_one_barrier<threads>(sum_squares, partials);
        inv_rms = rsqrtf(sum / width + 1e-6f);
    }
#pragma unroll
    for (int i = 0; i < packs_per_lane; ++i) {
        const int col = threadIdx.x + i * threads;
        const Pack w = weight[col];
        Pack result;
#pragma unroll
        for (int j = 0; j < pack_size; ++j) {
            float normalized = __bfloat162float(cached[i].items[j]) * inv_rms;
            result.items[j] = __float2bfloat16_rn(normalized * (1.f + __bfloat162float(w.items[j])));
        }
        output[row_start + col] = result;
    }
}
}  // namespace

// Dense BF16 [rows, 4096], raw BF16 checkpoint weight, independent output.
extern "C" int qwen35_norm(const void* x, const void* w, void* y, int rows,
                           int use_cub, cudaStream_t stream) {
    if (rows < 0 || (use_cub != 0 && use_cub != 1)) return cudaErrorInvalidValue;
    if (rows == 0) return cudaSuccess;
    if (!x || !w || !y ||
        (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
         reinterpret_cast<uintptr_t>(y)) % alignof(Pack) != 0) return cudaErrorInvalidValue;

    auto input = static_cast<const Pack*>(x);
    auto weight = static_cast<const Pack*>(w);
    auto output = static_cast<Pack*>(y);
    if (use_cub) normalize<true><<<rows, threads, 0, stream>>>(input, weight, output);
    else normalize<false><<<rows, threads, 0, stream>>>(input, weight, output);
    return cudaGetLastError();
}
