"""Run the exported eight HumanEval cases per engine inside a separate CPU test container."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path, help="score_public.py --code-cases output")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    commands = json.loads(a.cases.read_bytes())
    results = defaultdict(dict)
    for case in commands:
        with TemporaryDirectory() as directory:
            try:
                proc = subprocess.run([sys.executable, "-I", "-S", "-c", case["program"]], cwd=directory,
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      timeout=5)
                status = "pass" if proc.returncode == 0 else "fail"
            except subprocess.TimeoutExpired:
                status = "timeout"
        results[case["run"]][case["key"]] = status
    for label, rows in results.items():
        if len(rows) != 8:
            raise ValueError(f"expected eight different HumanEval tasks in {label}")
    a.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
