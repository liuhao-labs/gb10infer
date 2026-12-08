#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace gb10_bf16 {
__device__ __forceinline__ uint4 load_pack(const uint4* address) {
#ifdef GB10_PLAIN_CUDA
    return *address;
#else
    uint4 v;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address) : "memory");
    return v;
#endif
}

__device__ __forceinline__ void store_pack(uint4* address, uint4 v) {
#ifdef GB10_PLAIN_CUDA
    *address = v;
#else
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" ::
                 "l"(address), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}

__device__ __forceinline__ float2 unpack_pair(unsigned value) {
    return make_float2(__uint_as_float(value << 16), __uint_as_float(value & 0xffff0000u));
}

__device__ __forceinline__ unsigned pack_pair(float low, float high) {
#ifdef GB10_PLAIN_CUDA
    const __nv_bfloat162_raw raw = __floats2bfloat162_rn(low, high);
    return unsigned(raw.x) | (unsigned(raw.y) << 16);
#else
    unsigned packed;
    // PTX places its first source in the high half of the register.
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(high), "f"(low));
    return packed;
#endif
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}
template <int Threads>
__device__ __forceinline__ float inverse_rms_4096(float sum_squares) {
    const unsigned lane = threadIdx.x % 32;
    __shared__ float partials[Threads / 32];
    const float partial = warp_sum(sum_squares);
    if (lane == 0) partials[threadIdx.x / 32] = partial;
    __syncthreads();
    const float total = warp_sum(lane < Threads / 32 ? partials[lane] : 0.f);
    return rsqrtf(__shfl_sync(0xffffffff, total, 0) / 4096.f + 1e-6f);
}
}  // namespace gb10_bf16
