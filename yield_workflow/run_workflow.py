"""Run the complete, configuration-driven yield-estimation workflow."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--from-step", choices=("environment", "optical", "dataset", "cv"), default="environment")
    parser.add_argument("--to-step", choices=("environment", "optical", "dataset", "cv"), default="cv")
    args = parser.parse_args()
    steps = ["environment", "optical", "dataset", "cv"]
    start, stop = steps.index(args.from_step), steps.index(args.to_step)
    if start > stop:
        raise ValueError("--from-step must precede --to-step")
    config = args.config.resolve()
    for step in steps[start:stop + 1]:
        command = [sys.executable, str(ROOT / "src" / f"{step}.py"), "--config", str(config)]
        print("\n==>", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

