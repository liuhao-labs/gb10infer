"""Build the GB10 zero-copy dual-rail RDMA extension for the installed PyTorch/CUDA ABI."""

import argparse
from pathlib import Path

from torch.utils.cpp_extension import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[1] / "src/gb10infer/backends/gb10/rdma_allreduce.cu"
    load(
        name="gb10_rdma",
        sources=[str(src)],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "-lineinfo", "-gencode=arch=compute_121,code=sm_121"],
        extra_ldflags=["-libverbs", "-lpthread"],
        build_directory=str(out),
        is_python_module=True,
    )
    print(out / "gb10_rdma.so")


if __name__ == "__main__":
    main()
