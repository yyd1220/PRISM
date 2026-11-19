#!/usr/bin/env python3
"""Run PRISM NS-3 policies and collect experiment tables."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from schedule_common import SchedulerConfig, load_jobs, parse_rate_gbps, read_schedule, validate_schedule


def parse_kv_line(line: str) -> dict[str, str]:
    parts = line.strip().split()
    data: dict[str, str] = {"record": parts[0]} if parts else {}
    for token in parts[1:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        data[key] = value
    return data


def parse_float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "0"))
    except ValueError:
        return 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lower = int(rank)
    upper = min(len(ordered) - 1, lower + 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def add_job_aggregates(summary: dict[str, str], jobs: list[dict[str, str]]) -> None:
    jcts = [parse_float(row, "jct_sec") for row in jobs]
    delays = [parse_float(row, "admission_delay_sec") for row in jobs]
    completed = [row for row in jobs if row.get("completed", "false").lower() == "true"]
    completed_jcts = [parse_float(row, "jct_sec") for row in completed]
    priorities = [parse_float(row, "priority_level") for row in jobs]
    confidences = [parse_float(row, "confidence") for row in jobs if parse_float(row, "confidence") >= 0.0]
    downlink_bytes = sum(parse_float(row, "downlink_rx_bytes") for row in jobs)
    proactive_delay = sum(1 for row in jobs if row.get("decision") == "PROACTIVE_DELAY")
    resource_wait = sum(1 for row in jobs if "RESOURCE_WAIT" in row.get("decision", ""))

    denom = max(1, len(jobs))
    summary["avg_jct_sec"] = f"{sum(jcts) / denom:.6f}"
    summary["p95_jct_sec"] = f"{percentile(jcts, 0.95):.6f}"
    summary["p99_jct_sec"] = f"{percentile(jcts, 0.99):.6f}"
    summary["avg_completed_jct_sec"] = (
        f"{sum(completed_jcts) / len(completed_jcts):.6f}" if completed_jcts else ""
    )
    summary["p95_completed_jct_sec"] = (
        f"{percentile(completed_jcts, 0.95):.6f}" if completed_jcts else ""
    )
    summary["avg_admission_delay_sec"] = f"{sum(delays) / denom:.6f}"
    summary["completed_jobs"] = str(len(completed))
    summary["incomplete_jobs"] = str(len(jobs) - len(completed))
    summary["completion_rate"] = f"{len(completed) / denom:.6f}"
    summary["downlink_rx_bytes"] = str(int(downlink_bytes))
    summary["avg_priority_level"] = f"{sum(priorities) / denom:.6f}"
    summary["avg_confidence"] = f"{sum(confidences) / max(1, len(confidences)):.6f}"
    summary["proactive_delay_decisions"] = str(proactive_delay)
    summary["resource_wait_decisions"] = str(resource_wait)


def run_command(command: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            cwd=str(cwd),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        stdout += f"\nTIMEOUT after {timeout} seconds: {' '.join(command)}\n"
        return subprocess.CompletedProcess(command, 124, stdout)


def install_and_build(args: argparse.Namespace) -> None:
    install_script = args.prism_root / "tools" / "install_into_ns3.py"
    result = run_command(
        [sys.executable, str(install_script), "--ns3-root", str(args.ns3_root)],
        args.prism_root,
        args.timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(f"install failed:\n{result.stdout}")

    result = run_command([sys.executable, "ns3", "build", "prism-macrobenchmark"], args.ns3_root, args.timeout)
    if result.returncode != 0:
        raise RuntimeError(f"build failed:\n{result.stdout}")


def read_solver_metadata(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    runtime = 0.0
    statuses: list[str] = []
    gaps: list[float] = []
    for row in rows:
        runtime += parse_float(row, "runtime_sec")
        if row.get("status"):
            statuses.append(row["status"])
        gap = parse_float(row, "mip_gap")
        if gap > 0.0:
            gaps.append(gap)
    result = {
        "solver_metadata": str(path),
        "solver_runtime_sec": f"{runtime:.6f}",
        "solver_status": ";".join(sorted(set(statuses))),
    }
    if gaps:
        result["solver_mip_gap"] = f"{max(gaps):.6f}"
    return result


def scheduler_command(args: argparse.Namespace, mode: str, schedule_path: Path, metadata_path: Path) -> list[str]:
    common = [
        "--trace",
        str(args.trace),
        "--schedule-out",
        str(schedule_path),
        "--metadata-out",
        str(metadata_path),
        "--hosts",
        str(args.hosts),
        "--leafs",
        str(args.leafs),
        "--spines",
        str(args.spines),
        "--gpus-per-host",
        str(args.gpus_per_host),
        "--priority-levels",
        str(args.priority_levels),
        "--confidence-threshold",
        str(args.confidence_threshold),
        "--alpha-placement",
        str(args.alpha_placement),
        "--beta-routing",
        str(args.beta_routing),
        "--gamma-ina",
        str(args.gamma_ina),
        "--epsilon-link",
        str(args.epsilon_link),
        "--aggregation-delay-sec",
        str(args.aggregation_delay_sec),
        "--aggregation-ratio",
        str(args.aggregation_ratio),
        "--host-rate-gbps",
        str(parse_rate_gbps(args.host_rate)),
        "--spine-rate-gbps",
        str(parse_rate_gbps(args.spine_rate)),
        "--time-scale",
        str(args.time_scale),
        "--rate-scale",
        str(args.rate_scale),
        "--max-jobs",
        str(args.max_jobs),
    ]
    if mode == "RollingHorizonPRISM":
        return [
            sys.executable,
            str(args.prism_root / "tools" / "rolling_horizon_scheduler.py"),
            *common,
            "--horizon-sec",
            str(args.proactive_lookahead_sec),
            "--time-limit-sec",
            str(args.scheduler_time_limit_sec),
            "--mip-gap",
            str(args.scheduler_mip_gap),
            "--delay-penalty",
            str(args.scheduler_delay_penalty),
        ]
    raise ValueError(f"no scheduler command for mode={mode}")


def prepare_schedule(args: argparse.Namespace, mode: str, out_dir: Path) -> tuple[str, Path | None, dict[str, str]]:
    if mode != "RollingHorizonPRISM":
        return mode, None, {}
    schedule_dir = out_dir / "schedules" / mode
    schedule_path = schedule_dir / "schedule.csv"
    metadata_path = schedule_dir / "solver_metadata.csv"
    schedule_dir.mkdir(parents=True, exist_ok=True)
    if mode == "RollingHorizonPRISM" and args.rolling_horizon_schedule is not None:
        source_schedule = args.rolling_horizon_schedule
        if not source_schedule.is_file():
            raise RuntimeError(f"RollingHorizonPRISM schedule does not exist: {source_schedule}")
        config = SchedulerConfig(
            hosts=args.hosts,
            leafs=args.leafs,
            spines=args.spines,
            gpus_per_host=args.gpus_per_host,
            priority_levels=args.priority_levels,
            confidence_threshold=args.confidence_threshold,
            proactive_lookahead_sec=args.proactive_lookahead_sec * args.time_scale,
            alpha_placement=args.alpha_placement,
            beta_routing=args.beta_routing,
            gamma_ina=args.gamma_ina,
            epsilon_link=args.epsilon_link,
            aggregation_delay_sec=args.aggregation_delay_sec,
            aggregation_ratio=args.aggregation_ratio,
            host_rate_gbps=parse_rate_gbps(args.host_rate),
            spine_rate_gbps=parse_rate_gbps(args.spine_rate),
            time_scale=args.time_scale,
            rate_scale=args.rate_scale,
        )
        try:
            entries = read_schedule(source_schedule)
            jobs = load_jobs(args.trace, args.max_jobs, config)
            validate_schedule(entries, jobs, config)
        except ValueError as exc:
            raise RuntimeError(f"RollingHorizonPRISM schedule is incompatible with this experiment: {exc}") from exc
        shutil.copy2(source_schedule, schedule_path)
        source_metadata = source_schedule.with_name(f"{source_schedule.stem}_metadata.csv")
        if source_metadata.is_file():
            shutil.copy2(source_metadata, metadata_path)
        (schedule_dir / "scheduler.log").write_text(
            f"Reused deterministic RollingHorizonPRISM schedule: {source_schedule}\n",
            encoding="utf-8",
        )
        return "ScheduleReplay", schedule_path, read_solver_metadata(metadata_path)
    command = scheduler_command(args, mode, schedule_path, metadata_path)
    result = run_command(command, args.prism_root, args.timeout)
    (schedule_dir / "scheduler.log").write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"{mode} schedule generation failed:\n{result.stdout[-4000:]}")
    return "ScheduleReplay", schedule_path, read_solver_metadata(metadata_path)


def run_policy(args: argparse.Namespace, mode: str, out_dir: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    actual_mode, schedule_path, solver_summary = prepare_schedule(args, mode, out_dir)
    run_string = (
        f"prism-macrobenchmark --trace={args.trace.as_posix()} --mode={actual_mode} "
        f"--hosts={args.hosts} --leafs={args.leafs} --spines={args.spines} "
        f"--gpusPerHost={args.gpus_per_host} "
        f"--hostRate={args.host_rate} --spineRate={args.spine_rate} "
        f"--queueSize={args.queue_size} --packetSize={args.packet_size} "
        f"--timeScale={args.time_scale} --rateScale={args.rate_scale} "
        f"--simLimit={args.sim_limit} --stopSlack={args.stop_slack} "
        f"--maxJobs={args.max_jobs} "
        f"--confidenceThreshold={args.confidence_threshold} "
        f"--proactiveLookaheadSec={args.proactive_lookahead_sec} "
        f"--alphaPlacement={args.alpha_placement} "
        f"--betaRouting={args.beta_routing} "
        f"--gammaIna={args.gamma_ina} "
        f"--epsilonLink={args.epsilon_link} "
        f"--enableDownlink={'true' if args.enable_downlink else 'false'} "
        f"--aggregationDelaySec={args.aggregation_delay_sec} "
        f"--aggregationRatio={args.aggregation_ratio} "
        f"--jctCompletionTimeoutSec={args.jct_completion_timeout_sec} "
        f"--priorityLevels={args.priority_levels} "
        f"--varysSmallCoflowGb={args.varys_small_coflow_gb} "
        f"--tiresiasServiceQuantumSec={args.tiresias_service_quantum_sec} "
        f"--rateControlQuantumSec={args.rate_control_quantum_sec}"
    )
    if schedule_path is not None:
        run_string += f" --schedule={schedule_path.as_posix()}"
    if args.verbose_plan:
        run_string += " --verbosePlan=true"

    started = time.time()
    result = run_command([sys.executable, "ns3", "run", run_string], args.ns3_root, args.timeout)
    elapsed = time.time() - started

    log_path = out_dir / f"{mode}.log"
    log_path.write_text(result.stdout, encoding="utf-8")
    has_summary = any(line.startswith("PRISM_SUMMARY") for line in result.stdout.splitlines())
    if result.returncode != 0 and not has_summary:
        raise RuntimeError(f"{mode} failed, see {log_path}\n{result.stdout[-4000:]}")

    summary: dict[str, str] | None = None
    jobs: list[dict[str, str]] = []
    flows = 0
    for line in result.stdout.splitlines():
        if line.startswith("PRISM_SUMMARY"):
            summary = parse_kv_line(line)
        elif line.startswith("PRISM_JOB_RESULT"):
            record = parse_kv_line(line)
            record["mode"] = mode
            jobs.append(record)
        elif line.startswith("PRISM_FLOW"):
            flows += 1
    if summary is None:
        raise RuntimeError(f"{mode} produced no PRISM_SUMMARY, see {log_path}")

    summary["mode"] = mode
    summary["elapsed_wall_sec"] = f"{elapsed:.3f}"
    summary["flow_records"] = str(flows)
    summary["log"] = str(log_path)
    summary.update(solver_summary)
    add_job_aggregates(summary, jobs)
    return summary, jobs


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, args: argparse.Namespace, summaries: list[dict[str, str]]) -> None:
    baseline = summaries[0]
    lines = [
        "# PRISM NS-3 Lingjun Experiment Report",
        "",
        "## Configuration",
        "",
        f"- Trace: `{args.trace}`",
        f"- Modes: `{', '.join(args.modes)}`",
        f"- Topology: `{args.hosts}` hosts, `{args.leafs}` leaf switches, `{args.spines}` spine switches",
        f"- GPU capacity: `{args.gpus_per_host}` GPUs per host",
        f"- Link rates: host-leaf `{args.host_rate}`, leaf-spine `{args.spine_rate}`",
        f"- Scaling: timeScale `{args.time_scale}`, rateScale `{args.rate_scale}`, simLimit `{args.sim_limit}`",
        f"- Packet size: `{args.packet_size}` bytes, queue size `{args.queue_size}`",
        f"- PRISM formula parameters: tau `{args.confidence_threshold}`, alpha `{args.alpha_placement}`, beta `{args.beta_routing}`, gamma `{args.gamma_ina}`, epsilon `{args.epsilon_link}`",
        f"- INA downlink: enabled `{args.enable_downlink}`, aggregationDelaySec `{args.aggregation_delay_sec}`, aggregationRatio `{args.aggregation_ratio}`",
        f"- JCT completion: TCP byte-completion with timeout `{args.jct_completion_timeout_sec}` simulated seconds after planned completion",
        f"- Priority compression queues: `{args.priority_levels}`",
        f"- VarysLite threshold: `{args.varys_small_coflow_gb}` scaled Gbit; TiresiasLite service quantum: `{args.tiresias_service_quantum_sec}` scaled seconds; rate-control quantum: `{args.rate_control_quantum_sec}` simulated seconds",
        "",
        "## Summary",
        "",
        "| Mode | Jobs | Completed | Delivered Weighted Goodput | Completed Weighted Goodput | Delivery Proxy | Censored Avg JCT (s) | Completed Avg JCT (s) | Completed P95 JCT (s) | Avg Delay (s) | Downlink RX Bytes | Proactive | Reactive | Resource Wait | Queue Drops |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        delivery_proxy = parse_float(row, "total_sink_rx_bytes") / max(1.0, parse_float(row, "total_flow_rx_bytes"))
        lines.append(
            "| {mode} | {jobs} | {completed}/{jobs} | {wg:.6f} | {completed_wg:.6f} | {dp:.6f} | {rmst_jct} | {avg_completed_jct} | {p95_completed_jct} | {avg_delay} | {downlink} | {proactive} | {reactive} | {wait} | {qd} |".format(
                mode=row["mode"],
                jobs=row.get("jobs", ""),
                completed=row.get("completed_jobs", ""),
                wg=parse_float(row, "weighted_goodput"),
                completed_wg=parse_float(row, "completed_weighted_goodput"),
                dp=delivery_proxy,
                rmst_jct=row.get("avg_jct_sec", ""),
                avg_completed_jct=row.get("avg_completed_jct_sec", ""),
                p95_completed_jct=row.get("p95_completed_jct_sec", ""),
                avg_delay=row.get("avg_admission_delay_sec", ""),
                downlink=row.get("downlink_rx_bytes", ""),
                proactive=row.get("proactive_decisions", ""),
                reactive=row.get("reactive_decisions", ""),
                wait=row.get("resource_wait_decisions", ""),
                qd=row.get("queue_disc_drop_packets", ""),
            )
        )

    base_wg = max(1e-9, parse_float(baseline, "weighted_goodput"))
    lines += [
        "",
        "## Relative Delivered Weighted Goodput",
        "",
        f"Baseline for normalization: `{baseline['mode']}`. This counts bytes received before a timeout.",
        "",
        "| Mode | Delivered Weighted Goodput | Relative To Baseline |",
        "|---|---:|---:|",
    ]
    for row in summaries:
        wg = parse_float(row, "weighted_goodput")
        lines.append(f"| {row['mode']} | {wg:.6f} | {wg / base_wg:.6f} |")

    base_completed_wg = max(1e-9, parse_float(baseline, "completed_weighted_goodput"))
    lines += [
        "",
        "## Relative Completed Weighted Goodput",
        "",
        "Only jobs with `completed=true` contribute their full target byte budget.",
        "",
        "| Mode | Completed Weighted Goodput | Relative To Baseline |",
        "|---|---:|---:|",
    ]
    for row in summaries:
        completed_wg = parse_float(row, "completed_weighted_goodput")
        lines.append(f"| {row['mode']} | {completed_wg:.6f} | {completed_wg / base_completed_wg:.6f} |")

    lines += [
        "",
        "## Scheduling Diagnostics",
        "",
        "| Mode | Avg Confidence | Avg Priority Level | Proactive Delay | Resource Wait | P99 JCT (s) | Wall Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['mode']} | {row.get('avg_confidence', '')} | {row.get('avg_priority_level', '')} | "
            f"{row.get('proactive_delay_decisions', '')} | {row.get('resource_wait_decisions', '')} | "
            f"{row.get('p99_jct_sec', '')} | {row.get('elapsed_wall_sec', '')} |"
        )

    lines += [
        "",
        "## Solver Metadata",
        "",
        "| Mode | Solver Status | Solver Runtime (s) | Solver MIP Gap | Metadata |",
        "|---|---|---:|---:|---|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['mode']} | {row.get('solver_status', '')} | {row.get('solver_runtime_sec', '')} | "
            f"{row.get('solver_mip_gap', '')} | `{row.get('solver_metadata', '')}` |"
        )

    lines += [
        "",
        "## Policy Definitions",
        "",
        "- `RollingHorizonPRISM`: causal offline rolling-horizon scheduler using arrived jobs, active state, waiting queue, and prediction-derived synthetic jobs only.",
        "- `PRISM`: trace-driven worker placement when available, INA root on a leaf for rack-local jobs or least-loaded spine for cross-leaf jobs, with DSCP/TOS priority for predicted high-impact jobs.",
        "- `PRISMNoPrediction`: controlled PRISM ablation using the same trace worker placement, INA-root mechanism, reactive least-loaded-spine choice, and resource feasibility path, while ignoring all confidence, future-arrival, predicted-GPU, and confidence-interval inputs. It also disables prediction-triggered placement, admission delay, and priority assignment.",
        "- `ECMP`: production/trace worker placement when available, switch root selected by deterministic job hash across equal-cost spine choices, best-effort TOS.",
        "- `CruxLite`: paper-inspired intensity-aware priority plus least-loaded spine selection; this is not an official Crux implementation.",
        "- `VarysLite`: Varys-inspired, non-clairvoyant SEBF-style coflow controller with trace worker placement and deterministic ECMP root selection. It uses submitted finite-byte demand and discrete bottleneck-aware rate epochs, not prediction fields; it is not an official Varys replay.",
        "- `RapierLite`: Rapier-inspired reactive coflow controller with trace worker placement. It selects the least-congested feasible spine from current active-link pressure and uses SEBF-style bottleneck-aware rate epochs; it does not read prediction fields and is not an official Rapier replay.",
        "- `TiresiasLite`: Tiresias-inspired MLFQ transport-service approximation with deterministic ECMP roots. It pauses and resumes a TCP coflow at rate-control epochs according to attained network service; it does not reproduce Tiresias's GPU-level job preemption or placement policy.",
        "",
        "## Files",
        "",
        f"- Summary CSV: `{path.parent / 'summary.csv'}`",
        f"- Job-level CSV: `{path.parent / 'jobs.csv'}`",
        f"- Raw logs: `{path.parent}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    artifact_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prism-root", type=Path, default=artifact_root)
    parser.add_argument("--ns3-root", type=Path, required=True)
    parser.add_argument("--trace", type=Path, default=artifact_root / "traces" / "lingjun_busiest_80_predictive.csv")
    parser.add_argument("--out-dir", type=Path, default=artifact_root / "results")
    parser.add_argument("--modes", nargs="+", default=["PRISM", "RollingHorizonPRISM", "CruxLite", "ECMP", "VarysLite", "RapierLite", "TiresiasLite"])
    parser.add_argument("--hosts", type=int, default=128)
    parser.add_argument("--leafs", type=int, default=16)
    parser.add_argument("--spines", type=int, default=4)
    parser.add_argument("--gpus-per-host", type=int, default=8)
    parser.add_argument("--host-rate", default="25Gbps")
    parser.add_argument("--spine-rate", default="2Gbps")
    parser.add_argument("--queue-size", default="2000p")
    parser.add_argument("--packet-size", type=int, default=4096)
    parser.add_argument("--time-scale", type=float, default=0.001)
    parser.add_argument("--rate-scale", type=float, default=0.08)
    parser.add_argument("--sim-limit", type=float, default=30.0)
    parser.add_argument("--stop-slack", type=float, default=0.5)
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--verbose-plan", action="store_true")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--proactive-lookahead-sec", type=float, default=60.0)
    parser.add_argument("--alpha-placement", type=float, default=1.0)
    parser.add_argument("--beta-routing", type=float, default=1.0)
    parser.add_argument("--gamma-ina", type=float, default=0.5)
    parser.add_argument("--epsilon-link", type=float, default=0.001)
    parser.add_argument("--enable-downlink", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aggregation-delay-sec", type=float, default=0.0005)
    parser.add_argument("--aggregation-ratio", type=float, default=0.1)
    parser.add_argument("--jct-completion-timeout-sec", type=float, default=5.0)
    parser.add_argument("--priority-levels", type=int, default=4)
    parser.add_argument("--varys-small-coflow-gb", type=float, default=0.01)
    parser.add_argument("--tiresias-service-quantum-sec", type=float, default=0.01)
    parser.add_argument("--rate-control-quantum-sec", type=float, default=0.002)
    parser.add_argument(
        "--rolling-horizon-schedule",
        type=Path,
        help="Reuse a compatible RollingHorizonPRISM schedule when its solver is unavailable.",
    )
    parser.add_argument("--scheduler-time-limit-sec", type=float, default=5.0)
    parser.add_argument("--scheduler-mip-gap", type=float, default=0.05)
    parser.add_argument("--scheduler-delay-penalty", type=float, default=10.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")

    if not args.skip_build:
        install_and_build(args)

    summaries: list[dict[str, str]] = []
    job_rows: list[dict[str, str]] = []
    for mode in args.modes:
        print(f"RUN {mode}", flush=True)
        summary, jobs = run_policy(args, mode, args.out_dir)
        summaries.append(summary)
        job_rows.extend(jobs)
        print(f"DONE {mode} weighted_goodput={summary.get('weighted_goodput')}", flush=True)

    write_csv(args.out_dir / "summary.csv", summaries)
    write_csv(args.out_dir / "jobs.csv", job_rows)
    write_report(args.out_dir / "REPORT.md", args, summaries)
    print(f"WROTE {args.out_dir / 'summary.csv'}")
    print(f"WROTE {args.out_dir / 'jobs.csv'}")
    print(f"WROTE {args.out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
