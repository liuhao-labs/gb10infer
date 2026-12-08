#include "bf16_norm.cuh"

namespace {
constexpr int width = 4096;
constexpr int threads = 256;
constexpr int elements_per_pack = 8;
constexpr int packs_per_row = width / elements_per_pack;
constexpr int packs_per_thread = packs_per_row / threads;
static_assert(packs_per_row % threads == 0);

using gb10_bf16::load_pack;
using gb10_bf16::pack_pair;
using gb10_bf16::store_pack;
using gb10_bf16::unpack_pair;

__device__ __forceinline__ unsigned normalize_pair(unsigned x, unsigned weight, float inv) {
    const float2 v = unpack_pair(x);
    const float2 w = unpack_pair(weight);
    return pack_pair((v.x * inv) * (1.f + w.x), (v.y * inv) * (1.f + w.y));
}

// One CTA per (token, source). The two source norms have independent denominators.
__global__ void mtp_norm_concat_kernel(const uint4* embeds, const uint4* hidden,
                                       const uint4* embed_weight, const uint4* hidden_weight,
                                       uint4* output, long long embed_stride, long long hidden_stride) {
    const int source = blockIdx.y;
    const long long token = blockIdx.x;
    const uint4* input = source ? hidden + token * hidden_stride : embeds + token * embed_stride;
    const uint4* weight = source ? hidden_weight : embed_weight;
    uint4* out = output + (token * 2 + source) * packs_per_row;
    uint4 cached[packs_per_thread];
    float2 sums = make_float2(0.f, 0.f);
#pragma unroll
    for (int i = 0; i < packs_per_thread; ++i) {
        const uint4 v = load_pack(input + threadIdx.x + i * threads);
        cached[i] = v;
        const unsigned pairs[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (unsigned p : pairs) {
            const float2 x = unpack_pair(p);
            sums.x = fmaf(x.x, x.x, sums.x);
            sums.y = fmaf(x.y, x.y, sums.y);
        }
    }

    const float inv = gb10_bf16::inverse_rms_4096<threads>(sums.x + sums.y);

#pragma unroll
    for (int i = 0; i < packs_per_thread; ++i) {
        const int col = threadIdx.x + i * threads;
        const uint4 w = load_pack(weight + col);
        const uint4 v = cached[i];
        store_pack(out + col, make_uint4(normalize_pair(v.x, w.x, inv), normalize_pair(v.y, w.y, inv),
                                         normalize_pair(v.z, w.z, inv), normalize_pair(v.w, w.w, inv)));
    }
}
}  // namespace

// Internal launch ABI. The tensor binding validates shapes, dtype and vector alignment.
extern "C" cudaError_t gb10_mtp_norm_concat(const void* e, const void* h, const void* we,
                                            const void* wh, void* out, int rows,
                                            long long e_stride, long long h_stride, cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    mtp_norm_concat_kernel<<<dim3(rows, 2), threads, 0, stream>>>(
        static_cast<const uint4*>(e), static_cast<const uint4*>(h), static_cast<const uint4*>(we),
        static_cast<const uint4*>(wh), static_cast<uint4*>(out),
        e_stride / elements_per_pack, h_stride / elements_per_pack);
    return cudaGetLastError();
}
