"""Build the GB10 operator for the installed PyTorch/CUDA ABI."""

import argparse
from pathlib import Path

from torch.utils.cpp_extension import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[1] / "src/gb10infer/backends/gb10"
    sources = [src / name for name in ("mtp_binding.cpp", "mtp_norm_concat.cu", "residual_rmsnorm.cu")]
    load(name="gb10_mtp", sources=[str(f) for f in sources],
         extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_121,code=sm_121"],
         build_directory=str(out), is_python_module=False)
    print(out / "gb10_mtp.so")


if __name__ == "__main__":
    main()
