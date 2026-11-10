#!/usr/bin/env python3
"""Run the exact experiment families reported in the PRISM paper.

The script delegates packet-level execution to tools/run_experiments.py and
writes fresh, reproducible outputs under results/.  RollingHorizonPRISM uses
the supplied paper schedules by default; --solve-rh regenerates them and
therefore requires a working Gurobi installation.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "traces" / "lingjun_busiest_80_predictive.csv"
RUNNER = ROOT / "tools" / "run_experiments.py"
RH_SCHEDULES = ROOT / "schedules" / "rolling_horizon"

COMMON = [
    "--hosts", "128",
    "--leafs", "16",
    "--spines", "4",
    "--host-rate", "10Gbps",
    "--queue-size", "100p",
    "--packet-size", "32768",
    "--time-scale", "0.00005",
    "--rate-scale", "0.15",
    "--sim-limit", "20",
    "--stop-slack", "0.5",
    "--proactive-lookahead-sec", "60",
    "--jct-completion-timeout-sec", "10",
]

MAIN_20 = ["PRISM", "RollingHorizonPRISM", "CruxLite", "ECMP"]
MAIN_40_80 = [
    "PRISM",
    "RollingHorizonPRISM",
    "CruxLite",
    "ECMP",
    "VarysLite",
    "RapierLite",
    "TiresiasLite",
]


def invoke(
    args: argparse.Namespace,
    *,
    output: Path,
    modes: list[str],
    max_jobs: int,
    spine_rate: str,
    confidence_threshold: float,
    rh_schedule: Path | None = None,
) -> None:
    command = [
        sys.executable,
        str(RUNNER),
        "--prism-root",
        str(ROOT),
        "--ns3-root",
        str(args.ns3_root),
        "--trace",
        str(TRACE),
        "--out-dir",
        str(output),
        "--modes",
        *modes,
        "--spine-rate",
        spine_rate,
        "--max-jobs",
        str(max_jobs),
        "--timeout",
        str(args.timeout),
        "--confidence-threshold",
        str(confidence_threshold),
        *COMMON,
    ]
    if rh_schedule is not None and not args.solve_rh:
        command.extend(["--rolling-horizon-schedule", str(rh_schedule)])
    if args.skip_build or args.built:
        command.append("--skip-build")

    print("RUN", output.relative_to(args.out.resolve()))
    subprocess.run(command, check=True, cwd=ROOT)
    args.built = True


def run_main(args: argparse.Namespace) -> None:
    for jobs, modes in ((20, MAIN_20), (40, MAIN_40_80), (80, MAIN_40_80)):
        invoke(
            args,
            output=args.out / "main" / f"{jobs}jobs",
            modes=modes,
            max_jobs=jobs,
            spine_rate="225Mbps",
            confidence_threshold=0.5,
            rh_schedule=RH_SCHEDULES / f"{jobs}jobs.csv",
        )


def run_bandwidth(args: argparse.Namespace) -> None:
    # These are the exact rate points and threshold used for the capacity
    # sensitivity values cited in Evaluation.tex.
    for rate in ("225Mbps", "500Mbps", "1Gbps", "2Gbps"):
        invoke(
            args,
            output=args.out / "bandwidth" / rate,
            modes=["PRISM", "CruxLite"],
            max_jobs=20,
            spine_rate=rate,
            confidence_threshold=0.2,
        )


def run_prediction(args: argparse.Namespace) -> None:
    for jobs in (20, 40, 80):
        invoke(
            args,
            output=args.out / "prediction" / f"{jobs}jobs",
            modes=["PRISM", "PRISMNoPrediction"],
            max_jobs=jobs,
            spine_rate="225Mbps",
            confidence_threshold=0.5,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("main", "bandwidth", "prediction", "all"))
    parser.add_argument("--ns3-root", type=Path, required=True, help="Path to a configured NS-3 source tree.")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="Directory for fresh experiment outputs.")
    parser.add_argument("--timeout", type=int, default=900, help="Per-policy timeout in seconds.")
    parser.add_argument("--skip-build", action="store_true", help="Reuse an already built prism-macrobenchmark binary.")
    parser.add_argument("--solve-rh", action="store_true", help="Regenerate RH schedules with Gurobi instead of replaying supplied schedules.")
    args = parser.parse_args()
    args.ns3_root = args.ns3_root.resolve()
    args.out = args.out.resolve()
    args.built = False

    if not TRACE.is_file():
        raise SystemExit(f"missing paper trace: {TRACE}")
    if not (args.ns3_root / "ns3").is_file():
        raise SystemExit(f"--ns3-root is not an NS-3 tree: {args.ns3_root}")
    if args.scenario in {"main", "all"}:
        run_main(args)
    if args.scenario in {"bandwidth", "all"}:
        run_bandwidth(args)
    if args.scenario in {"prediction", "all"}:
        run_prediction(args)


if __name__ == "__main__":
    main()
