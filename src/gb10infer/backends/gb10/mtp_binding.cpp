#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <climits>
#include <cstdint>

extern "C" cudaError_t gb10_mtp_norm_concat(const void*, const void*, const void*, const void*,
                                            void*, int, long long, long long, cudaStream_t);
extern "C" cudaError_t gb10_residual_squares(const void*, const void*, void*, int, long long,
                                             long long, cudaStream_t);
extern "C" cudaError_t gb10_residual_scale(const void*, const void*, const void*, const float*, void*,
                                           void*, int, long long, long long, cudaStream_t);

namespace {
constexpr int64_t width = 4096;

at::Tensor aligned_rows(const at::Tensor& t) {
    if (t.stride(-1) == 1 && (t.dim() == 1 || t.stride(0) % 8 == 0) &&
        reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 16 == 0) return t;
    // contiguous() may keep a dense view with an unaligned storage offset.
    return t.clone(at::MemoryFormat::Contiguous);
}

void check_type(const at::Tensor& tensor, const at::Device& device) {
    TORCH_CHECK(tensor.scalar_type() == at::kBFloat16 && tensor.device() == device &&
                tensor.layout() == at::kStrided, "all inputs must be strided BF16 on the same GPU");
}

void check_inputs(const at::Tensor& a, const at::Tensor& b, const at::Tensor& w) {
    TORCH_CHECK(a.is_cuda() && a.dim() == 2 && a.size(1) == width && a.sizes() == b.sizes(),
                "expected matching CUDA [tokens, 4096] inputs");
    TORCH_CHECK(w.dim() == 1 && w.size(0) == width, "expected a [4096] weight");
    TORCH_CHECK(a.size(0) <= INT_MAX, "token count exceeds the CUDA grid limit");
    for (const auto* t : {&a, &b, &w}) check_type(*t, a.device());
}

at::Tensor norm_concat(const at::Tensor& embeds, const at::Tensor& hidden,
                       const at::Tensor& embed_weight, const at::Tensor& hidden_weight) {
    check_inputs(embeds, hidden, embed_weight);
    TORCH_CHECK(hidden_weight.sizes() == embed_weight.sizes(), "expected two [4096] weights");
    check_type(hidden_weight, embeds.device());
    const auto rows = embeds.size(0);
    const c10::cuda::CUDAGuard guard(embeds.device());
    auto output = at::empty({rows, 2 * width}, embeds.options());
    if (rows == 0) return output;
    const auto e = aligned_rows(embeds), h = aligned_rows(hidden);
    const auto we = aligned_rows(embed_weight), wh = aligned_rows(hidden_weight);
    C10_CUDA_CHECK(gb10_mtp_norm_concat(e.const_data_ptr(), h.const_data_ptr(), we.const_data_ptr(),
                                        wh.const_data_ptr(), output.data_ptr(), static_cast<int>(rows),
                                        e.stride(0), h.stride(0), c10::cuda::getCurrentCUDAStream()));
    return output;
}

using Pair = std::tuple<at::Tensor, at::Tensor>;

Pair residual_norm(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight) {
    check_inputs(x, residual, weight);
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options()), next = at::empty(x.sizes(), x.options());
    if (x.size(0) > 0) {
        const auto a = aligned_rows(x), r = aligned_rows(residual), w = aligned_rows(weight);
        const auto rows = static_cast<int>(x.size(0));
        const auto stream = c10::cuda::getCurrentCUDAStream();
        auto squares = at::empty(x.sizes(), x.options().dtype(at::kFloat));
        C10_CUDA_CHECK(gb10_residual_squares(a.const_data_ptr(), r.const_data_ptr(), squares.data_ptr(),
                                            rows, a.stride(0), r.stride(0), stream));
        // Preserve the model's FP32 reduction tree. Small differences here can change a later greedy token.
        const auto means = at::mean(squares, {-1}, true);
        C10_CUDA_CHECK(gb10_residual_scale(a.const_data_ptr(), r.const_data_ptr(), w.const_data_ptr(),
                                          means.const_data_ptr<float>(), y.data_ptr(), next.data_ptr(),
                                          rows, a.stride(0), r.stride(0), stream));
    }
    return {y, next};
}

Pair meta_residual_norm(const at::Tensor& x, const at::Tensor&, const at::Tensor&) {
    return {at::empty_symint(x.sym_sizes(), x.options()), at::empty_symint(x.sym_sizes(), x.options())};
}

at::Tensor meta_norm_concat(const at::Tensor& embeds, const at::Tensor&, const at::Tensor&,
                            const at::Tensor&) {
    return at::empty_symint({embeds.sym_size(0), 2 * width}, embeds.options());
}
}  // namespace

TORCH_LIBRARY(gb10infer, m) {
    m.def("mtp_norm_concat(Tensor embeds, Tensor hidden, Tensor embed_weight, Tensor hidden_weight) -> Tensor");
    m.def("residual_rmsnorm(Tensor x, Tensor residual, Tensor weight) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(gb10infer, CUDA, m) {
    m.impl("mtp_norm_concat", norm_concat);
    m.impl("residual_rmsnorm", residual_norm);
}
TORCH_LIBRARY_IMPL(gb10infer, Meta, m) {
    m.impl("mtp_norm_concat", meta_norm_concat);
    m.impl("residual_rmsnorm", meta_residual_norm);
}
