// GB10 small-M NVFP4 MoE. CUTLASS sees the weight rows as M and the routed tokens as N.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace gb10_nvfp4 {
using namespace cute;
using namespace cutlass;
using FP4 = float_e2m1_t;
using ScaledFP4 = nv_float4_t<FP4>;
using Scale = float_ue4m3_t;
using Output = bfloat16_t;
using Arch = arch::Sm120;
using Op = arch::OpClassBlockScaledTensorOp;
using VerifyTile = Shape<_128, _32, _128>;
using Cluster = Shape<_1, _1, _1>;
using OutputLayout = layout::ColumnMajor;
using Problems = gemm::GroupProblemShape<Shape<int, int, int>>;
using Epilogue = typename epilogue::collective::CollectiveBuilder<
    Arch, Op, VerifyTile, Cluster, epilogue::collective::EpilogueTileAuto, float, float,
    Output, OutputLayout*, 8, Output, OutputLayout*, 8, epilogue::collective::EpilogueScheduleAuto,
    epilogue::fusion::LinearCombination<Output, float, Output, float>>::CollectiveOp;
using Mainloop = typename gemm::collective::CollectiveBuilder<
    Arch, Op, ScaledFP4, layout::RowMajor*, 32, ScaledFP4, layout::ColumnMajor*, 32, float,
    VerifyTile, Cluster, gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    gemm::collective::KernelScheduleAuto>::CollectiveOp;
using VerifyKernel = gemm::kernel::GemmUniversal<Problems, Mainloop, Epilogue>;
using Gemm = gemm::device::GemmUniversalAdapter<VerifyKernel>;

struct Descriptors {
    static constexpr int capacity = 256;
    const FP4 *weight[capacity], *input[capacity];
    const Scale *weight_scale[capacity], *input_scale[capacity];
    const float* alpha[capacity];
    Output* output[capacity];
    VerifyKernel::InternalStrideA weight_stride[capacity];
    VerifyKernel::InternalStrideB input_stride[capacity];
    VerifyKernel::InternalStrideC output_stride[capacity];
    Mainloop::InternalLayoutSFA weight_sf_layout[capacity];
    Mainloop::InternalLayoutSFB input_sf_layout[capacity];
    Problems::UnderlyingProblemShape shapes[capacity];
};

__global__ void describe(Descriptors* table, const int* active, const int* offsets, const int* sf_offsets,
                         const FP4* weights, const FP4* inputs, const Scale* weight_scales,
                         const Scale* input_scales, const float* alpha, Output* output,
                         int width, int channels) {
    const int group = threadIdx.x;
    const int id = active[group];
    // Graph replay keeps a fixed launch size. Unused slots describe zero columns.
    const int expert = max(id, 0), start = offsets[expert];
    const int rows = id < 0 ? 0 : offsets[expert + 1] - start;
    const int64_t weight_row = int64_t(expert) * channels;
    table->weight[group] = weights + weight_row * (width / 2);
    table->input[group] = inputs + int64_t(start) * (width / 2);
    table->weight_scale[group] = weight_scales + weight_row * (width / 16);
    table->input_scale[group] = input_scales + int64_t(sf_offsets[expert]) * (width / 16);
    table->alpha[group] = alpha + expert;
    table->output[group] = output + int64_t(start) * channels;
    table->weight_stride[group] = make_stride(int64_t(width), _1{}, _0{});
    table->input_stride[group] = make_stride(int64_t(width), _1{}, _0{});
    const auto mnk = make_shape(channels, rows, width, 1);
    table->weight_sf_layout[group] = Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(mnk);
    table->input_sf_layout[group] = Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(mnk);
    table->output_stride[group] = cutlass::make_cute_packed_stride(
        VerifyKernel::InternalStrideC{}, make_shape(channels, rows, 1));
    table->shapes[group] = make_shape(channels, rows, width);
}

at::Tensor verify_mm(const at::Tensor& input, const at::Tensor& weights, const at::Tensor& input_scales,
                     const at::Tensor& weight_scales, const at::Tensor& alpha, const at::Tensor& active,
                     const at::Tensor& offsets, const at::Tensor& scale_offsets) {
    for (const auto* t : {&input, &weights, &input_scales, &weight_scales, &alpha, &active, &offsets, &scale_offsets}) {
        TORCH_CHECK(t->is_cuda() && t->device() == input.device() && t->is_contiguous(),
                    "expected contiguous NVFP4 tensors on one CUDA device");
    }
    TORCH_CHECK(input.dim() == 2 && weights.dim() == 3 && input.scalar_type() == at::kByte &&
                weights.scalar_type() == at::kByte && input.size(1) == weights.size(2), "invalid packed inputs");
    const int experts = weights.size(0), channels = weights.size(1), width = 2 * input.size(1);
    const int groups = active.numel();
    TORCH_CHECK(groups > 0 && groups <= experts && experts <= Descriptors::capacity &&
                width % 64 == 0 && channels % 128 == 0 && width > 0 && channels > 0, "invalid verifier shape");
    TORCH_CHECK(alpha.numel() == experts && alpha.scalar_type() == at::kFloat &&
                active.scalar_type() == at::kInt && offsets.scalar_type() == at::kInt &&
                scale_offsets.scalar_type() == at::kInt && offsets.numel() == experts + 1 &&
                scale_offsets.numel() == experts + 1, "invalid expert metadata");
    TORCH_CHECK(weight_scales.scalar_type() == at::kFloat8_e4m3fn && input_scales.scalar_type() == at::kFloat8_e4m3fn &&
                weight_scales.sizes() == at::IntArrayRef({experts, channels, width / 16}) &&
                input_scales.dim() == 2 && input_scales.size(1) == width / 16, "invalid NVFP4 block scales");

    const c10::cuda::CUDAGuard guard(input.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    auto storage = at::empty({int64_t(sizeof(Descriptors))}, input.options());
    auto table = static_cast<Descriptors*>(storage.data_ptr());
    auto output = at::empty({input.size(0), channels}, input.options().dtype(at::kBFloat16));
    describe<<<1, groups, 0, stream>>>(table, active.const_data_ptr<int>(), offsets.const_data_ptr<int>(),
        scale_offsets.const_data_ptr<int>(), static_cast<const FP4*>(weights.const_data_ptr()),
        static_cast<const FP4*>(input.const_data_ptr()), static_cast<const Scale*>(weight_scales.const_data_ptr()),
        static_cast<const Scale*>(input_scales.const_data_ptr()), alpha.const_data_ptr<float>(),
        static_cast<Output*>(output.data_ptr()), width, channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    KernelHardwareInfo hw{};
    hw.device_id = input.get_device();
    hw.sm_count = at::cuda::getDeviceProperties(hw.device_id)->multiProcessorCount;
    VerifyKernel::TileSchedulerArguments scheduler{};
    scheduler.raster_order = gemm::kernel::detail::RasterOrderOptions::AlongM;
    VerifyKernel::MainloopArguments mainloop{table->weight, table->weight_stride, table->input, table->input_stride,
        table->weight_scale, table->weight_sf_layout, table->input_scale, table->input_sf_layout};
    VerifyKernel::EpilogueArguments epilogue{{}, nullptr, table->output_stride, table->output, table->output_stride};
    epilogue.thread.alpha_ptr_array = table->alpha;
    epilogue.thread.dAlpha = {_0{}, _0{}, 1};
    epilogue.thread.beta = 0.f;
    VerifyKernel::Arguments args{gemm::GemmUniversalMode::kGrouped, {groups, table->shapes, nullptr},
                                 mainloop, epilogue, hw, scheduler};
    Gemm op;
    auto workspace = at::empty({int64_t(Gemm::get_workspace_size(args))}, input.options());
    TORCH_CHECK(op.can_implement(args) == Status::kSuccess, "unsupported NVFP4 verifier GEMM");
    TORCH_CHECK(op.initialize(args, workspace.data_ptr(), stream) == Status::kSuccess, "NVFP4 verifier setup failed");
    TORCH_CHECK(op.run(stream) == Status::kSuccess, "NVFP4 verifier launch failed");
    return output;
}
}  // namespace gb10_nvfp4

TORCH_LIBRARY_FRAGMENT(gb10infer, m) {
    m.def("nvfp4_verify_mm(Tensor input, Tensor weights, Tensor input_scales, Tensor weight_scales, "
          "Tensor alpha, Tensor active, Tensor offsets, Tensor scale_offsets) -> Tensor");
}
TORCH_LIBRARY_IMPL(gb10infer, CUDA, m) {
    m.impl("nvfp4_verify_mm", gb10_nvfp4::verify_mm);
}
