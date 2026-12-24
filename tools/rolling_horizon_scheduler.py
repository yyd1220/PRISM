#!/usr/bin/env python3
"""Generate a causal rolling-horizon PRISM schedule with Gurobi."""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from schedule_common import (
    INA_SLOTS_PER_ROOT,
    Job,
    ScheduleEntry,
    SchedulerConfig,
    SchedulerState,
    clone_entry,
    generate_candidates,
    gpu_per_worker,
    ina_interval,
    ina_reservations,
    ina_slot_overflow,
    leaf_of_host,
    load_jobs,
    validate_schedule,
    write_schedule,
    write_solver_metadata,
)


@dataclass(frozen=True)
class Candidate:
    index: int
    job: Job
    entry: ScheduleEntry


def schedule_end(entry: ScheduleEntry, job: Job, config: SchedulerConfig) -> float:
    return entry.effective_start_sec + job.run_sec + config.aggregation_delay_sec + job.run_sec * max(0.0, config.aggregation_ratio)


def trusted_prediction_job(source: Job, current_time: float, config: SchedulerConfig, synthetic_id: int) -> Job | None:
    if source.confidence < config.confidence_threshold:
        return None
    if source.predicted_delta_sec <= 0.0 or source.predicted_delta_sec > config.proactive_lookahead_sec:
        return None
    predicted_total = source.predicted_total_gpu
    if predicted_total <= 0:
        if source.predicted_gpu_bucket <= 0:
            return None
        predicted_total = [8, 32, 128, 512][min(3, max(0, source.predicted_gpu_bucket))]
    workers = max(1, min(config.hosts, math.ceil(predicted_total / max(1, config.gpus_per_host // 2))))
    return Job(
        job_id=synthetic_id,
        submit_sec=current_time + source.predicted_delta_sec,
        run_sec=max(source.run_sec, 1e-6),
        rate_gbps=max(source.rate_gbps, 1e-9),
        tos=0,
        src_node=source.src_node,
        dst_node=source.dst_node,
        num_workers=workers,
        total_gpu=predicted_total,
        intensity=max(source.intensity, predicted_total / 8.0),
        worker_nodes=(),
        confidence=source.confidence,
        predicted_delta_sec=0.0,
        predicted_total_gpu=0,
        predicted_gpu_bucket=0,
    )


def link_loads(candidate: Candidate, config: SchedulerConfig) -> dict[str, float]:
    workers = candidate.entry.worker_nodes
    per_worker = candidate.job.rate_gbps / max(1, len(workers))
    by_leaf: dict[int, int] = {}
    for worker in workers:
        leaf = leaf_of_host(worker, config)
        by_leaf[leaf] = by_leaf.get(leaf, 0) + 1
    loads: dict[str, float] = {}
    for leaf, count in by_leaf.items():
        loads[f"hostleaf:{leaf}"] = loads.get(f"hostleaf:{leaf}", 0.0) + per_worker * count
        if candidate.entry.ina_root_type == "spine":
            link = f"leafspine:{leaf}:{candidate.entry.ina_root_id}"
            loads[link] = loads.get(link, 0.0) + per_worker * count
    return loads


def active_host_usage(active_entries: list[ScheduleEntry], active_jobs: list[Job], now: float, config: SchedulerConfig) -> dict[int, int]:
    jobs_by_id = {job.job_id: job for job in active_jobs}
    used: dict[int, int] = {}
    for entry in active_entries:
        job = jobs_by_id.get(entry.job_id)
        if job is None:
            continue
        if entry.effective_start_sec <= now < schedule_end(entry, job, config):
            gpw = gpu_per_worker(job, config)
            for worker in entry.worker_nodes:
                used[worker] = used.get(worker, 0) + gpw
    return used


def active_link_usage(active_entries: list[ScheduleEntry], active_jobs: list[Job], now: float, config: SchedulerConfig) -> dict[str, float]:
    jobs_by_id = {job.job_id: job for job in active_jobs}
    usage: dict[str, float] = {}
    for entry in active_entries:
        job = jobs_by_id.get(entry.job_id)
        if job is None:
            continue
        if entry.effective_start_sec <= now < schedule_end(entry, job, config):
            loads = link_loads(Candidate(-1, job, entry), config)
            for link, value in loads.items():
                usage[link] = usage.get(link, 0.0) + value
    return usage


def status_name(gp: object, status: int) -> str:
    for name in ("OPTIMAL", "TIME_LIMIT", "INFEASIBLE", "INF_OR_UNBD", "SUBOPTIMAL"):
        if getattr(gp.GRB, name, None) == status:
            return name
    return str(status)


def solve_visible(
    gp: object,
    jobs: list[Job],
    synthetic_ids: set[int],
    active_entries: list[ScheduleEntry],
    active_jobs: list[Job],
    current_time: float,
    config: SchedulerConfig,
    time_limit_sec: float,
    mip_gap: float,
    delay_penalty: float,
    verbose: bool,
) -> tuple[list[ScheduleEntry], dict[str, object]]:
    state = SchedulerState(current_time_sec=current_time, active_entries=tuple(active_entries), active_jobs=tuple(active_jobs))
    candidates: list[Candidate] = []
    idx = 0
    active_jobs_by_id = {active.job_id: active for active in active_jobs}
    known_release_times = sorted(
        {
            schedule_end(entry, active_jobs_by_id[entry.job_id], config)
            for entry in active_entries
            if entry.job_id in active_jobs_by_id and schedule_end(entry, active_jobs_by_id[entry.job_id], config) >= current_time
        }
    )
    for job in jobs:
        start_options = [max(current_time, job.submit_sec)]
        start_options.extend(release for release in known_release_times if release >= max(current_time, job.submit_sec))
        for start_time in sorted(set(start_options))[:8]:
            job_state = SchedulerState(
                current_time_sec=start_time,
                active_entries=tuple(active_entries),
                active_jobs=tuple(active_jobs),
            )
            for entry in generate_candidates(job, job_state, config)[:10]:
                decision = "RH_PROACTIVE" if synthetic_ids else "RH_REACTIVE_FALLBACK"
                if job.job_id in synthetic_ids:
                    decision = "RH_SYNTHETIC"
                delay = max(0.0, start_time - job.submit_sec)
                candidates.append(
                    Candidate(
                        idx,
                        job,
                        clone_entry(
                            entry,
                            effective_start_sec=start_time,
                            admission_delay_sec=delay,
                            total_cost=entry.total_cost + delay,
                            decision=decision,
                        ),
                    )
                )
                idx += 1
    if not candidates:
        return [], {"status": "NO_CANDIDATES", "candidates": 0}

    model = gp.Model("prism_rolling_horizon")
    model.Params.TimeLimit = time_limit_sec
    model.Params.MIPGap = mip_gap
    model.Params.OutputFlag = 1 if verbose else 0
    z = {cand.index: model.addVar(vtype=gp.GRB.BINARY, name=f"z_{cand.job.job_id}_{cand.index}") for cand in candidates}
    by_job: dict[int, list[Candidate]] = {}
    for cand in candidates:
        by_job.setdefault(cand.job.job_id, []).append(cand)
    for job in jobs:
        lhs = gp.quicksum(z[cand.index] for cand in by_job.get(job.job_id, ()))
        if job.job_id in synthetic_ids:
            model.addConstr(lhs <= 1, name=f"soft_assign_{job.job_id}")
        else:
            model.addConstr(lhs == 1, name=f"assign_{job.job_id}")

    times = sorted(
        {current_time}
        | {cand.entry.effective_start_sec for cand in candidates}
        | {schedule_end(cand.entry, cand.job, config) for cand in candidates}
        | {entry.effective_start_sec for entry in active_entries}
    )
    active_jobs_by_id = {job.job_id: job for job in active_jobs}
    times.extend(schedule_end(entry, active_jobs_by_id[entry.job_id], config) for entry in active_entries if entry.job_id in active_jobs_by_id)
    times = sorted(set(times))

    for now in times:
        active_used = active_host_usage(active_entries, active_jobs, now, config)
        for host in range(config.hosts):
            terms = []
            for cand in candidates:
                if cand.entry.effective_start_sec <= now < schedule_end(cand.entry, cand.job, config):
                    count = sum(1 for worker in cand.entry.worker_nodes if worker == host)
                    if count:
                        terms.append(count * gpu_per_worker(cand.job, config) * z[cand.index])
            if terms:
                model.addConstr(gp.quicksum(terms) + active_used.get(host, 0) <= config.gpus_per_host, name=f"gpu_{host}_{now:.6f}")

    hosts_per_leaf = max(1, config.hosts // config.leafs)
    link_capacity: dict[str, float] = {}
    for leaf in range(config.leafs):
        link_capacity[f"hostleaf:{leaf}"] = config.host_rate_gbps * hosts_per_leaf
        for spine in range(config.spines):
            link_capacity[f"leafspine:{leaf}:{spine}"] = config.spine_rate_gbps
    candidate_loads = {cand.index: link_loads(cand, config) for cand in candidates}
    for now in times:
        active_links = active_link_usage(active_entries, active_jobs, now, config)
        for link, cap in link_capacity.items():
            terms = [
                candidate_loads[cand.index][link] * z[cand.index]
                for cand in candidates
                if link in candidate_loads[cand.index]
                and cand.entry.effective_start_sec <= now < schedule_end(cand.entry, cand.job, config)
            ]
            if terms:
                model.addConstr(gp.quicksum(terms) + active_links.get(link, 0.0) <= cap, name=f"link_{link}_{now:.6f}")

    # Reserve one state slot per job during its planned interval at the root.
    reservations = ina_reservations(active_entries, active_jobs_by_id, config)
    candidate_jobs = {job.job_id: job for job in jobs}
    root_choices = defaultdict(list)
    for cand in candidates:
        entry = cand.entry
        begin, end = ina_interval(entry, candidate_jobs, config)
        root_choices[entry.ina_root_type, entry.ina_root_id].append((begin, end, cand.index))
    for (root_type, root_id), choices in root_choices.items():
        committed = reservations.get((root_type, root_id), ())
        # Occupancy can increase only at a candidate or committed start.
        starts = {begin for begin, _, _ in choices} | {begin for begin, _ in committed}
        for now in sorted(starts):
            remaining = INA_SLOTS_PER_ROOT - sum(begin <= now < end for begin, end in committed)
            terms = [z[index] for begin, end, index in choices if begin <= now < end]
            if len(terms) > remaining:
                model.addConstr(gp.quicksum(terms) <= remaining, name=f"ina_{root_type}_{root_id}_{now}")

    objective_terms = []
    for cand in candidates:
        benefit = cand.job.intensity * cand.job.rate_gbps * cand.job.run_sec
        if cand.job.job_id in synthetic_ids:
            benefit *= cand.job.confidence
        penalty = cand.entry.total_cost + delay_penalty * cand.entry.admission_delay_sec
        objective_terms.append((benefit - penalty) * z[cand.index])
    model.setObjective(gp.quicksum(objective_terms), gp.GRB.MAXIMIZE)
    model.optimize()

    metadata = {
        "status": status_name(gp, model.Status),
        "runtime_sec": f"{model.Runtime:.6f}",
        "objective": f"{model.ObjVal:.6f}" if model.SolCount else "",
        "mip_gap": f"{model.MIPGap:.6f}" if model.SolCount else "",
        "candidates": len(candidates),
        "synthetic_candidates": sum(1 for cand in candidates if cand.job.job_id in synthetic_ids),
    }
    if model.SolCount == 0:
        return [], metadata
    metadata["synthetic_selected"] = sum(
        1 for cand in candidates if cand.job.job_id in synthetic_ids and z[cand.index].X > 0.5
    )
    selected = [cand.entry for cand in candidates if z[cand.index].X > 0.5 and cand.job.job_id not in synthetic_ids]
    return selected, metadata


def fallback_entry(job: Job, active_entries: list[ScheduleEntry], active_jobs: list[Job], current_time: float, config: SchedulerConfig) -> ScheduleEntry:
    active_jobs_by_id = {active.job_id: active for active in active_jobs}
    start_options = [max(current_time, job.submit_sec)]
    start_options.extend(
        sorted(
            {
                schedule_end(entry, active_jobs_by_id[entry.job_id], config)
                for entry in active_entries
                if entry.job_id in active_jobs_by_id
                and schedule_end(entry, active_jobs_by_id[entry.job_id], config) >= max(current_time, job.submit_sec)
            }
        )
    )
    reservations = ina_reservations(active_entries, active_jobs_by_id, config)
    current_job = {job.job_id: job}
    for start_time in sorted(set(start_options)):
        state = SchedulerState(current_time_sec=start_time, active_entries=tuple(active_entries), active_jobs=tuple(active_jobs))
        for candidate in generate_candidates(job, state, config):
            interval = ina_interval(candidate, current_job, config)
            committed = reservations.get((candidate.ina_root_type, candidate.ina_root_id), ())
            if ina_slot_overflow([*committed, interval]) is not None:
                continue
            return clone_entry(
                candidate,
                decision="RH_FALLBACK",
                effective_start_sec=start_time,
                admission_delay_sec=max(0.0, start_time - job.submit_sec),
                total_cost=candidate.total_cost + max(0.0, start_time - job.submit_sec),
            )
    raise RuntimeError(f"no fallback candidate for job_id={job.job_id}")


def generate_schedule(args: argparse.Namespace, gp: object) -> tuple[list[ScheduleEntry], list[dict[str, object]], SchedulerConfig, list[Job]]:
    config = SchedulerConfig(
        hosts=args.hosts,
        leafs=args.leafs,
        spines=args.spines,
        gpus_per_host=args.gpus_per_host,
        priority_levels=args.priority_levels,
        confidence_threshold=args.confidence_threshold,
        proactive_lookahead_sec=args.horizon_sec * args.time_scale,
        alpha_placement=args.alpha_placement,
        beta_routing=args.beta_routing,
        gamma_ina=args.gamma_ina,
        epsilon_link=args.epsilon_link,
        aggregation_delay_sec=args.aggregation_delay_sec,
        aggregation_ratio=args.aggregation_ratio,
        host_rate_gbps=args.host_rate_gbps,
        spine_rate_gbps=args.spine_rate_gbps,
        time_scale=args.time_scale,
        rate_scale=args.rate_scale,
    )
    jobs = load_jobs(args.trace, args.max_jobs, config)
    waiting: list[Job] = []
    active_entries: list[ScheduleEntry] = []
    active_jobs: list[Job] = []
    committed: list[ScheduleEntry] = []
    metadata_rows: list[dict[str, object]] = []
    synthetic_counter = -1

    for job in jobs:
        current_time = job.submit_sec
        active_jobs_by_id = {active.job_id: active for active in active_jobs}
        active_entries = [
            entry
            for entry in active_entries
            if entry.job_id in active_jobs_by_id and schedule_end(entry, active_jobs_by_id[entry.job_id], config) > current_time
        ]
        active_ids = {entry.job_id for entry in active_entries}
        active_jobs = [active for active in active_jobs if active.job_id in active_ids]
        waiting.append(job)

        synthetic_jobs: list[Job] = []
        predicted = trusted_prediction_job(job, current_time, config, synthetic_counter)
        if predicted is not None:
            synthetic_jobs.append(predicted)
            synthetic_counter -= 1
        visible_jobs = list(waiting)
        solve_jobs = visible_jobs + synthetic_jobs
        synthetic_ids = {synthetic.job_id for synthetic in synthetic_jobs}

        selected, meta = solve_visible(
            gp,
            solve_jobs,
            synthetic_ids,
            active_entries,
            active_jobs,
            current_time,
            config,
            args.time_limit_sec,
            args.mip_gap,
            args.delay_penalty,
            args.verbose,
        )
        if not selected and synthetic_jobs:
            selected, meta = solve_visible(
                gp,
                visible_jobs,
                set(),
                active_entries,
                active_jobs,
                current_time,
                config,
                args.time_limit_sec,
                args.mip_gap,
                args.delay_penalty,
                args.verbose,
            )
            meta["retry_without_predictions"] = "true"

        selected_by_id = {entry.job_id: entry for entry in selected}
        if job.job_id not in selected_by_id:
            selected_by_id[job.job_id] = fallback_entry(job, active_entries, active_jobs, current_time, config)
            meta["fallback_used"] = "true"

        newly_committed: list[ScheduleEntry] = []
        entry = selected_by_id[job.job_id]
        committed_entry = clone_entry(
            entry,
            admission_delay_sec=max(0.0, entry.effective_start_sec - job.submit_sec),
        )
        newly_committed.append(committed_entry)
        waiting.remove(job)
        for entry in newly_committed:
            committed.append(entry)
            active_entries.append(entry)
            active_jobs.append(next(real for real in jobs if real.job_id == entry.job_id))

        metadata_rows.append(
            {
                "mode": "RollingHorizonPRISM",
                "event_time_sec": f"{current_time:.6f}",
                "visible_waiting_jobs": len(visible_jobs),
                "synthetic_prediction_jobs": len(synthetic_jobs),
                "used_future_real_jobs": "false",
                "committed_jobs": len(newly_committed),
                **meta,
            }
        )

    committed.sort(key=lambda entry: (entry.effective_start_sec, entry.job_id))
    validate_schedule(committed, jobs, config)
    return committed, metadata_rows, config, jobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--schedule-out", type=Path, required=True)
    parser.add_argument("--metadata-out", type=Path, required=True)
    parser.add_argument("--hosts", type=int, default=128)
    parser.add_argument("--leafs", type=int, default=16)
    parser.add_argument("--spines", type=int, default=4)
    parser.add_argument("--gpus-per-host", type=int, default=8)
    parser.add_argument("--priority-levels", type=int, default=4)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--horizon-sec", type=float, default=60.0)
    parser.add_argument("--alpha-placement", type=float, default=1.0)
    parser.add_argument("--beta-routing", type=float, default=1.0)
    parser.add_argument("--gamma-ina", type=float, default=0.5)
    parser.add_argument("--epsilon-link", type=float, default=0.001)
    parser.add_argument("--aggregation-delay-sec", type=float, default=0.0005)
    parser.add_argument("--aggregation-ratio", type=float, default=0.1)
    parser.add_argument("--host-rate-gbps", type=float, default=100.0)
    parser.add_argument("--spine-rate-gbps", type=float, default=100.0)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--rate-scale", type=float, default=1.0)
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--time-limit-sec", type=float, default=5.0)
    parser.add_argument("--mip-gap", type=float, default=0.05)
    parser.add_argument("--delay-penalty", type=float, default=10.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    try:
        import gurobipy as gp
    except Exception as exc:
        print(f"ERROR: gurobipy is not importable: {exc}", file=sys.stderr)
        return 2

    try:
        entries, metadata_rows, _config, _jobs = generate_schedule(args, gp)
    except Exception as exc:
        print(f"ERROR: rolling-horizon scheduler failed: {exc}", file=sys.stderr)
        return 1

    write_schedule(args.schedule_out, entries)
    write_solver_metadata(args.metadata_out, metadata_rows)
    print(f"WROTE {args.schedule_out}")
    print(f"WROTE {args.metadata_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
