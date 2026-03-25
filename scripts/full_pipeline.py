"""
scripts/full_pipeline.py -- Reproducible end-to-end pipeline
=============================================================

Orchestrates the full training -> evaluation -> visualization -> README update
pipeline for MIDAS. Cross-platform (Windows + Linux).

Usage:
    python scripts/full_pipeline.py                   # full pipeline
    python scripts/full_pipeline.py --skip-train       # skip step 1 (training)
    python scripts/full_pipeline.py --start-from 5     # resume from step 5
    python scripts/full_pipeline.py --dry-run          # print what would run
    python scripts/full_pipeline.py --dry-run --skip-train
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root: parent of scripts/
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# ANSI color helpers (work on Windows 10+ and all Linux/macOS terminals)
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    # Enable ANSI escape codes on Windows 10+
    os.system("")  # noqa: S605 — triggers VT100 mode

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"


def _can_encode_unicode() -> bool:
    """Check if stdout can handle Unicode markers."""
    try:
        "\u2713".encode(sys.stdout.encoding or "utf-8")
        return True
    except (UnicodeEncodeError, LookupError):
        return False

_USE_UNICODE = _can_encode_unicode()

def ok_mark() -> str:
    sym = "\u2713" if _USE_UNICODE else "[OK]"
    return f"{GREEN}{sym}{RESET}"


def fail_mark() -> str:
    sym = "\u2717" if _USE_UNICODE else "[FAIL]"
    return f"{RED}{sym}{RESET}"


def fmt_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes}m {secs:.0f}s"
    hours = int(minutes // 60)
    mins = minutes % 60
    return f"{hours}h {mins}m {secs:.0f}s"


# ---------------------------------------------------------------------------
# Pipeline steps (numbered 1..12)
# ---------------------------------------------------------------------------
STEPS = [
    ("1. Train all models", [sys.executable, "models/train_all.py"]),
    ("2. Evaluate models (v3)", [sys.executable, "models/evaluate_v3.py"]),
    ("3. Scientific analysis (bootstrap CI, Wilcoxon)", [sys.executable, "models/scientific_analysis.py"]),
    ("4. Per-scenario confusion matrices", [sys.executable, "models/per_scenario_confusion.py"]),
    ("5. Ablation study (all)", [sys.executable, "models/ablation_study.py", "--all"]),
    ("6. Threshold optimization", [sys.executable, "models/threshold_optimizer.py"]),
    ("7. Temporal voting", [sys.executable, "models/temporal_voting.py"]),
    ("8. Cross-model ensemble", [sys.executable, "models/cross_model_ensemble.py"]),
    ("9. Visualize results", [sys.executable, "models/visualize_results.py"]),
    ("10. Visualize ablation", [sys.executable, "models/visualize_ablation.py"]),
    ("11. Visualize showcase", [sys.executable, "models/visualize_showcase.py"]),
    ("12. Update README tables", [sys.executable, "scripts/update_readme.py"]),
]


def get_step_number(step_name: str) -> int:
    """Extract the step number from a step name like '5. Ablation study'."""
    return int(step_name.split(".")[0])


def run_step(name: str, cmd: list[str], cwd: Path, dry_run: bool = False) -> tuple[bool, float]:
    """Run a single pipeline step.

    Returns:
        (success, elapsed_seconds)
    """
    step_num = get_step_number(name)
    header = f"  [{step_num:>2}/12] {name}"

    print(f"\n{BOLD}{'=' * 70}{RESET}")
    print(f"{CYAN}{header}{RESET}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'=' * 70}")

    if dry_run:
        print(f"  {YELLOW}[DRY RUN] Skipped{RESET}")
        return True, 0.0

    # Build environment with PYTHONPATH set to project root
    env = os.environ.copy()
    pythonpath = str(cwd)
    if "PYTHONPATH" in env:
        pythonpath = pythonpath + os.pathsep + env["PYTHONPATH"]
    env["PYTHONPATH"] = pythonpath

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
        )
        elapsed = time.time() - t0

        if result.returncode != 0:
            print(f"\n  {fail_mark()} {RED}FAILED{RESET} ({fmt_time(elapsed)}) "
                  f"-- exit code {result.returncode}")
            return False, elapsed

        print(f"\n  {ok_mark()} {GREEN}OK{RESET} ({fmt_time(elapsed)})")
        return True, elapsed

    except FileNotFoundError as exc:
        elapsed = time.time() - t0
        print(f"\n  {fail_mark()} {RED}ERROR{RESET}: {exc}")
        return False, elapsed
    except KeyboardInterrupt:
        elapsed = time.time() - t0
        print(f"\n  {YELLOW}Interrupted by user{RESET} ({fmt_time(elapsed)})")
        return False, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MIDAS -- Full reproducible pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python scripts/full_pipeline.py                   # run everything
  python scripts/full_pipeline.py --skip-train       # skip training (step 1)
  python scripts/full_pipeline.py --start-from 5     # resume from step 5
  python scripts/full_pipeline.py --dry-run          # show plan without running
""",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip step 1 (training). Useful when you only want to re-evaluate.",
    )
    parser.add_argument(
        "--start-from",
        type=int,
        default=1,
        metavar="N",
        help="Resume pipeline from step N (1-12). Steps before N are skipped.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would run without executing anything.",
    )
    args = parser.parse_args()

    # Validate --start-from range
    if not 1 <= args.start_from <= 12:
        parser.error(f"--start-from must be between 1 and 12, got {args.start_from}")

    # Filter steps
    steps_to_run = []
    for name, cmd in STEPS:
        step_num = get_step_number(name)
        if step_num < args.start_from:
            continue
        if args.skip_train and step_num == 1:
            continue
        steps_to_run.append((name, cmd))

    # Header
    mode = ""
    if args.dry_run:
        mode = f" {YELLOW}[DRY RUN]{RESET}"
    print(f"\n{BOLD}MIDAS -- Full Pipeline{RESET}{mode}")
    print(f"  Steps: {len(steps_to_run)}  |  Project: {PROJECT_ROOT}")
    if args.start_from > 1:
        print(f"  Resuming from step {args.start_from}")
    if args.skip_train:
        print(f"  Training skipped (--skip-train)")
    print()

    if not steps_to_run:
        print("Nothing to run.")
        return 0

    # Run pipeline
    t_total = time.time()
    timings: list[tuple[str, float]] = []
    failed_step = None

    for name, cmd in steps_to_run:
        success, elapsed = run_step(name, cmd, PROJECT_ROOT, dry_run=args.dry_run)
        timings.append((name, elapsed))
        if not success:
            failed_step = name
            print(f"\n  {RED}Stopping pipeline due to failure in: {name}{RESET}")
            break

    elapsed_total = time.time() - t_total

    # Summary
    print(f"\n{BOLD}{'=' * 70}{RESET}")
    if failed_step:
        print(f"  {fail_mark()} {RED}Pipeline FAILED at: {failed_step}{RESET}")
    else:
        print(f"  {ok_mark()} {GREEN}Pipeline COMPLETED successfully{RESET}")

    # Timing breakdown
    if not args.dry_run and timings:
        print(f"\n  {BOLD}Timing breakdown:{RESET}")
        for step_name, step_time in timings:
            status = ok_mark() if step_name != failed_step else fail_mark()
            print(f"    {status} {step_name}: {fmt_time(step_time)}")

    print(f"\n  Total wall time: {BOLD}{fmt_time(elapsed_total)}{RESET}")
    print(f"{'=' * 70}\n")

    return 1 if failed_step else 0


if __name__ == "__main__":
    sys.exit(main())
