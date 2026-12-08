#include "bf16_norm.cuh"

namespace {
constexpr int threads = 128;
constexpr int packs_per_row = 4096 / 8;
constexpr int tiles_per_row = packs_per_row / threads;

__device__ __forceinline__ float2 add_pair(unsigned x, unsigned residual) {
    const float2 a = gb10_bf16::unpack_pair(x), b = gb10_bf16::unpack_pair(residual);
    return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}

__global__ void residual_squares_kernel(const uint4* x, const uint4* residual, float4* squares,
                                        long long x_stride, long long r_stride) {
    const long long row = blockIdx.x;
    const int col = blockIdx.y * threads + threadIdx.x;
    const uint4 a = gb10_bf16::load_pack(x + row * x_stride + col);
    const uint4 b = gb10_bf16::load_pack(residual + row * r_stride + col);
    const float2 p = add_pair(a.x, b.x), q = add_pair(a.y, b.y);
    const float2 r = add_pair(a.z, b.z), s = add_pair(a.w, b.w);
    const long long index = 2 * (row * packs_per_row + col);
    squares[index] = make_float4(p.x * p.x, p.y * p.y, q.x * q.x, q.y * q.y);
    squares[index + 1] = make_float4(r.x * r.x, r.y * r.y, s.x * s.x, s.y * s.y);
}

__global__ void residual_scale_kernel(const uint4* x, const uint4* residual, const uint4* weight,
                                      const float* means, uint4* y, uint4* next_residual,
                                      long long x_stride, long long r_stride) {
    const long long row = blockIdx.x;
    const int col = blockIdx.y * threads + threadIdx.x;
    const uint4 a = gb10_bf16::load_pack(x + row * x_stride + col);
    const uint4 b = gb10_bf16::load_pack(residual + row * r_stride + col);
    const uint4 w = gb10_bf16::load_pack(weight + col);
    const unsigned xp[] = {a.x, a.y, a.z, a.w}, rp[] = {b.x, b.y, b.z, b.w};
    const unsigned wp[] = {w.x, w.y, w.z, w.w};
    const float inv = rsqrtf(__fadd_rn(means[row], 1e-6f));
    unsigned normalized[4], rounded[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 v = add_pair(xp[j], rp[j]);
        const float2 weight_pair = gb10_bf16::unpack_pair(wp[j]);
        // The normalized output consumes the unrounded sum, unlike the residual output.
        rounded[j] = gb10_bf16::pack_pair(v.x, v.y);
        normalized[j] = gb10_bf16::pack_pair((v.x * inv) * (1.f + weight_pair.x),
                                             (v.y * inv) * (1.f + weight_pair.y));
    }
    const long long index = row * packs_per_row + col;
    gb10_bf16::store_pack(y + index, make_uint4(normalized[0], normalized[1], normalized[2], normalized[3]));
    gb10_bf16::store_pack(next_residual + index, make_uint4(rounded[0], rounded[1], rounded[2], rounded[3]));
}
}  // namespace

extern "C" cudaError_t gb10_residual_squares(const void* x, const void* r, void* squares, int rows,
                                            long long x_stride, long long r_stride, cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    residual_squares_kernel<<<dim3(rows, tiles_per_row), threads, 0, stream>>>(
        static_cast<const uint4*>(x), static_cast<const uint4*>(r), static_cast<float4*>(squares),
        x_stride / 8, r_stride / 8);
    return cudaGetLastError();
}

extern "C" cudaError_t gb10_residual_scale(const void* x, const void* r, const void* w, const float* means,
                                          void* y, void* next, int rows, long long x_stride,
                                          long long r_stride, cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    residual_scale_kernel<<<dim3(rows, tiles_per_row), threads, 0, stream>>>(
        static_cast<const uint4*>(x), static_cast<const uint4*>(r), static_cast<const uint4*>(w), means,
        static_cast<uint4*>(y), static_cast<uint4*>(next), x_stride / 8, r_stride / 8);
    return cudaGetLastError();
}
