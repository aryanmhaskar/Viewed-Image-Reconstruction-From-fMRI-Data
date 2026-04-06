"""
run_pipeline.py — Run the full reconstruction pipeline.

Usage:
    python scripts/run_pipeline.py                    # Run all stages
    python scripts/run_pipeline.py --stage 1          # Run only stage 1 (data loading)
    python scripts/run_pipeline.py --stage 2-4        # Run stages 2 through 4
    python scripts/run_pipeline.py --stage 5 --gpu    # Run reconstruction on GPU
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


STAGES = {
    1: ("01_load_data.py", "Load and inspect data"),
    2: ("02_pca_fit.py", "Fit PCA on training voxels"),
    3: ("03_extract_vgg19.py", "Extract VGG19 features"),
    4: ("04_train_decoders.py", "Train ridge regression decoders"),
    5: ("05_reconstruct.py", "Gradient descent reconstruction"),
    6: ("06_evaluate.py", "Evaluate reconstruction quality"),
}


def run_stage(stage_num: int):
    """Run a single pipeline stage."""
    script, description = STAGES[stage_num]
    script_path = Path(__file__).parent / script

    print(f"\n{'='*70}")
    print(f" STAGE {stage_num}: {description}")
    print(f" Script: {script}")
    print(f"{'='*70}\n")

    start = time.time()
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(Path(__file__).parent.parent),
    )
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\n*** STAGE {stage_num} FAILED (exit code {result.returncode}) ***")
        sys.exit(1)

    print(f"\n--- Stage {stage_num} completed in {elapsed:.1f}s ---")


def parse_stage_range(stage_str: str) -> list:
    """Parse stage argument like '1', '2-4', '1,3,5'."""
    stages = []
    for part in stage_str.split(","):
        if "-" in part:
            start, end = part.split("-")
            stages.extend(range(int(start), int(end) + 1))
        else:
            stages.append(int(part))
    return sorted(set(stages))


def main():
    parser = argparse.ArgumentParser(description="Run the VIM-1 reconstruction pipeline")
    parser.add_argument(
        "--stage", type=str, default="1-6",
        help="Which stages to run: '1-6' (all), '1', '2-4', '1,3,5'"
    )
    args = parser.parse_args()

    stages = parse_stage_range(args.stage)

    print("=" * 70)
    print(" VIM-1 DEEP IMAGE RECONSTRUCTION PIPELINE")
    print(f" Stages to run: {stages}")
    print("=" * 70)

    total_start = time.time()
    for s in stages:
        if s not in STAGES:
            print(f"Unknown stage: {s}. Valid stages: {list(STAGES.keys())}")
            sys.exit(1)
        run_stage(s)

    total_elapsed = time.time() - total_start
    print(f"\n{'='*70}")
    print(f" PIPELINE COMPLETE — Total time: {total_elapsed:.1f}s")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
