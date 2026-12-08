"""Summarize generation NVTX ranges from an nsys SQLite export (--cuda-graph-trace=node)."""

import argparse
import json
from pathlib import Path
import sqlite3


def union(intervals):
    spans = []
    for a, b in sorted(intervals):
        if spans and a <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], b))
        elif b > a:
            spans.append((a, b))
    return spans


def duration(spans):
    return sum(b - a for a, b in spans)


def overlap(left, right):
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def summarize(db, start, end, tid):
    tables = {s for s, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    bounds = " WHERE start < ? AND end > ?"
    gpu_bounds = bounds + " AND globalPid=? AND deviceId=0"
    # Nsight stores the local thread ID in the low 24 bits of globalTid.
    process = tid & ~0xffffff
    gpu = []
    for activity in ("KERNEL", "MEMCPY", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + activity
        if table in tables:
            gpu.extend((max(a, start), min(b, end)) for a, b in db.execute(
                "SELECT start,end FROM " + table + gpu_bounds, (end, start, process)))
    gpu = union(gpu)
    if not gpu:
        raise ValueError("missing CUDA device activity")
    runtime = db.execute("SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                         "JOIN StringIds ON nameId=StringIds.id" + bounds + " AND globalTid=?", (end, start, tid))
    api = {}
    for a, b, name in runtime:
        name = name.split("_v")[0]
        api.setdefault(name, []).append((max(a, start), min(b, end)))
    waits = union([span for name in ("cudaStreamSynchronize", "cudaEventSynchronize",
                                     "cudaDeviceSynchronize", "cudaMemcpyAsync")
                   for span in api.get(name, [])])
    wait_busy = overlap(waits, gpu)
    gpu_ns, wall_ns = duration(gpu), end - start
    # Demangled cuBLAS/CUTLASS, ATen row-scaled and Marlin GEMMs in the GB10 traces.
    gemm = db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON demangledName=StringIds.id"
                      + gpu_bounds + " AND (value LIKE 'nvjet%mma%' OR value LIKE '%cutlass::%gemm%'"
                                     " OR value LIKE '%marlin::Marlin<%' OR value LIKE '%marlin_moe_wna16::Marlin<%')",
                      (end, start, process))
    gemm_ns = duration(union((max(a, start), min(b, end)) for a, b in gemm))
    kernels = db.execute("SELECT value,count(*),sum(min(end,?)-max(start,?)) FROM CUPTI_ACTIVITY_KIND_KERNEL "
                         "JOIN StringIds ON shortName=StringIds.id" + gpu_bounds + " GROUP BY shortName ORDER BY 3 DESC",
                         (end, start, end, start, process))
    return {"wall_ms": wall_ns / 1e6, "gpu_active_ms": gpu_ns / 1e6,
            "gemm_ms": gemm_ns / 1e6, "gemm_pct_wall": 100 * gemm_ns / wall_ns,
            "gpu_gap_ms": (wall_ns - gpu_ns) / 1e6, "gpu_active_pct": 100 * gpu_ns / wall_ns,
            "sync_memcpy_api_ms": duration(waits) / 1e6, "sync_memcpy_overlap_gpu_ms": wait_busy / 1e6,
            "sync_memcpy_overlap_gpu_gap_ms": (duration(waits) - wait_busy) / 1e6,
            "api": {k: {"calls": len(v), "ms": duration(union(v)) / 1e6} for k, v in api.items()},
            "kernels": {k: {"calls": n, "ms": ns / 1e6} for k, n, ns in kernels}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    with sqlite3.connect(a.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("SELECT text,start,end,globalTid FROM NVTX_EVENTS "
                            "WHERE text LIKE 'generation/%' AND end IS NOT NULL ORDER BY start")
        cases = {name.split("/", 1)[1]: summarize(db, start, end, tid) for name, start, end, tid in ranges}
    if not cases:
        raise ValueError("no generation ranges")
    a.output.write_text(json.dumps(cases, indent=2) + "\n")
    for name, case in cases.items():
        print(name, {k: round(v, 3) for k, v in case.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
