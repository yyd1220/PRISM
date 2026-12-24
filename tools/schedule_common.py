#!/usr/bin/env python3
"""Shared helpers for PRISM offline schedule generation."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

INA_SLOTS_PER_ROOT = 2


@dataclass(frozen=True)
class Job:
    job_id: int
    submit_sec: float
    run_sec: float
    rate_gbps: float
    tos: int
    src_node: int
    dst_node: int
    num_workers: int
    total_gpu: int
    intensity: float
    worker_nodes: tuple[int, ...]
    confidence: float
    predicted_delta_sec: float
    predicted_total_gpu: int
    predicted_gpu_bucket: int


@dataclass(frozen=True)
class ScheduleEntry:
    job_id: int
    action: str
    effective_start_sec: float
    worker_nodes: tuple[int, ...]
    ina_root_type: str
    ina_root_id: int
    priority_level: int
    tos: int
    decision: str
    confidence: float
    placement_cost: float
    routing_cost: float
    ina_cost: float
    total_cost: float
    admission_delay_sec: float


@dataclass(frozen=True)
class SchedulerConfig:
    hosts: int = 128
    leafs: int = 16
    spines: int = 4
    gpus_per_host: int = 8
    priority_levels: int = 4
    confidence_threshold: float = 0.5
    proactive_lookahead_sec: float = 60.0
    alpha_placement: float = 1.0
    beta_routing: float = 1.0
    gamma_ina: float = 0.5
    epsilon_link: float = 0.001
    aggregation_delay_sec: float = 0.0005
    aggregation_ratio: float = 0.1
    host_rate_gbps: float = 100.0
    spine_rate_gbps: float = 100.0
    time_scale: float = 1.0
    rate_scale: float = 1.0


@dataclass(frozen=True)
class SchedulerState:
    current_time_sec: float
    active_entries: tuple[ScheduleEntry, ...] = ()
    active_jobs: tuple[Job, ...] = ()


def parse_node_list(value: str) -> tuple[int, ...]:
    nodes: list[int] = []
    current = ""
    for ch in value:
        if ch in ";| ":
            if current:
                try:
                    nodes.append(int(current))
                except ValueError:
                    pass
                current = ""
        else:
            current += ch
    if current:
        try:
            nodes.append(int(current))
        except ValueError:
            pass
    return tuple(nodes)


def parse_rate_gbps(value: str | float | int) -> float:
    if isinstance(value, (float, int)):
        return float(value)
    text = str(value).strip().lower()
    if text.endswith("gbps"):
        return float(text[:-4])
    if text.endswith("mbps"):
        return float(text[:-4]) / 1000.0
    if text.endswith("kbps"):
        return float(text[:-4]) / 1_000_000.0
    if text.endswith("bps"):
        return float(text[:-3]) / 1_000_000_000.0
    return float(text)


def _get(row: dict[str, str], key: str, fallback: str = "") -> str:
    value = row.get(key, "")
    return fallback if value == "" else value


def _get_float(row: dict[str, str], key: str, fallback: float = 0.0) -> float:
    try:
        return float(_get(row, key, str(fallback)))
    except ValueError:
        return fallback


def _get_int(row: dict[str, str], key: str, fallback: int = 0) -> int:
    value = _get_float(row, key, float(fallback))
    return fallback if value < 0 else int(value)


def load_jobs(path: Path, max_jobs: int = 0, config: SchedulerConfig | None = None) -> list[Job]:
    cfg = config or SchedulerConfig()
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    jobs: list[Job] = []
    for row in rows:
        workers = _get_int(row, "num_workers", 0) or _get_int(row, "workers", 0)
        total_gpu = _get_int(row, "total_gpu", workers * 4)
        if workers <= 0:
            workers = max(2, math.ceil(_get_float(row, "rate_gbps", 1.0) / 2.5))
        if total_gpu <= 0:
            total_gpu = workers * 4
        jobs.append(
            Job(
                job_id=_get_int(row, "job_id"),
                submit_sec=_get_float(row, "submit_sec") * cfg.time_scale,
                run_sec=max(1e-6, _get_float(row, "run_sec", 1.0) * cfg.time_scale),
                rate_gbps=max(1e-9, _get_float(row, "rate_gbps", 1.0) * cfg.rate_scale),
                tos=_get_int(row, "tos"),
                src_node=_get_int(row, "src_node") % max(1, cfg.hosts),
                dst_node=_get_int(row, "dst_node") % max(1, cfg.hosts),
                num_workers=max(1, min(workers, cfg.hosts)),
                total_gpu=total_gpu,
                intensity=_get_float(row, "intensity", max(1.0, total_gpu / 8.0)),
                worker_nodes=parse_node_list(_get(row, "worker_nodes", "")),
                confidence=_get_float(row, "confidence", -1.0),
                predicted_delta_sec=_get_float(row, "predicted_delta_sec", 0.0) * cfg.time_scale,
                predicted_total_gpu=_get_int(row, "predicted_total_gpu", 0),
                predicted_gpu_bucket=_get_int(row, "predicted_gpu_bucket", 0),
            )
        )
        if max_jobs > 0 and len(jobs) >= max_jobs:
            break
    return sorted(jobs, key=lambda job: (job.submit_sec, job.job_id))


def leaf_of_host(host: int, config: SchedulerConfig) -> int:
    hosts_per_leaf = max(1, config.hosts // config.leafs)
    return min(config.leafs - 1, host // hosts_per_leaf)


def priority_tos(level: int, config: SchedulerConfig) -> int:
    if config.priority_levels <= 1 or level <= 0:
        return 0
    normalized = level / max(1, config.priority_levels - 1)
    if normalized >= 0.75:
        # NS-3 maps this TOS to SocketPriorityTag 6 (high queue band).
        return 0x30
    if normalized >= 0.50:
        # NS-3 maps this TOS to SocketPriorityTag 2 (middle queue band).
        return 0x28
    return 0


def compressed_priority_level(score: float, config: SchedulerConfig) -> int:
    if config.priority_levels <= 1 or score <= 2.0:
        return 0
    if score >= 36.0:
        return config.priority_levels - 1
    ratio = (score - 2.0) / 34.0
    return min(config.priority_levels - 1, int(math.floor(ratio * config.priority_levels)))


def worker_string(workers: Iterable[int]) -> str:
    return ";".join(str(worker) for worker in workers)


def gpu_per_worker(job: Job, config: SchedulerConfig) -> int:
    return max(1, min(config.gpus_per_host, math.ceil(max(1, job.total_gpu) / max(1, job.num_workers))))


def entry_end(entry: ScheduleEntry, jobs_by_id: dict[int, Job], config: SchedulerConfig) -> float:
    job = jobs_by_id[entry.job_id]
    return entry.effective_start_sec + job.run_sec + config.aggregation_delay_sec + job.run_sec * max(0.0, config.aggregation_ratio)


def ina_interval(entry: ScheduleEntry, jobs_by_id: dict[int, Job], config: SchedulerConfig) -> tuple[int, int]:
    """Use the simulator's nanosecond time grid for planned slot reservations."""
    return round(entry.effective_start_sec * 1e9), round(entry_end(entry, jobs_by_id, config) * 1e9)


def ina_reservations(
    entries: Iterable[ScheduleEntry], jobs_by_id: dict[int, Job], config: SchedulerConfig
) -> dict[tuple[str, int], list[tuple[int, int]]]:
    reservations: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    for entry in entries:
        if entry.ina_root_type in {"leaf", "spine"}:
            reservations[entry.ina_root_type, entry.ina_root_id].append(ina_interval(entry, jobs_by_id, config))
    return reservations


def ina_slot_overflow(intervals: Iterable[tuple[int, int]]) -> int | None:
    """Return the first overflow time in ns for half-open reservations."""
    changes = Counter()
    for start, end in intervals:
        changes[start] += 1
        changes[end] -= 1
    used = 0
    for now in sorted(changes):
        used += changes[now]
        if used > INA_SLOTS_PER_ROOT:
            return now
    return None


def placement_cost(workers: tuple[int, ...], config: SchedulerConfig) -> float:
    if not workers:
        return 1e9
    leafs = {leaf_of_host(worker, config) for worker in workers}
    unique_hosts = set(workers)
    return float(len(leafs) - 1) + 0.1 * (len(unique_hosts) / max(1, len(workers)))


def _link_names(workers: tuple[int, ...], root_type: str, root_id: int, config: SchedulerConfig) -> set[str]:
    links: set[str] = set()
    for leaf in {leaf_of_host(worker, config) for worker in workers}:
        links.add(f"hostleaf:{leaf}")
        if root_type == "spine":
            links.add(f"leafspine:{leaf}:{root_id}")
    return links


def _active_link_weights(state: SchedulerState, config: SchedulerConfig) -> dict[str, float]:
    jobs_by_id = {job.job_id: job for job in state.active_jobs}
    weights: dict[str, float] = {}
    for entry in state.active_entries:
        job = jobs_by_id.get(entry.job_id)
        if job is None:
            continue
        if not (entry.effective_start_sec <= state.current_time_sec < entry_end(entry, jobs_by_id, config)):
            continue
        per_worker = job.rate_gbps / max(1, len(entry.worker_nodes))
        for link in _link_names(entry.worker_nodes, entry.ina_root_type, entry.ina_root_id, config):
            weights[link] = weights.get(link, 0.0) + job.intensity * per_worker
    return weights


def _spine_aggregate_weight(active: dict[str, float], root_id: int) -> float:
    suffix = f":{root_id}"
    return sum(value for link, value in active.items() if link.startswith("leafspine:") and link.endswith(suffix))


def _stable_hash(value: int) -> int:
    value &= 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x7FEB352D) & 0xFFFFFFFF
    value ^= value >> 15
    value = (value * 0x846CA68B) & 0xFFFFFFFF
    value ^= value >> 16
    return value & 0xFFFFFFFF


def _spine_tie_break(job_id: int, root_id: int) -> float:
    hashed = _stable_hash(job_id ^ (0x9E3779B9 + root_id * 0x85EBCA6B))
    return (hashed % 1000) / 1_000_000.0


def routing_cost(workers: tuple[int, ...], root_type: str, root_id: int, state: SchedulerState, config: SchedulerConfig) -> float:
    active = _active_link_weights(state, config)
    cost = sum(config.epsilon_link + active.get(link, 0.0) for link in _link_names(workers, root_type, root_id, config))
    if root_type == "spine":
        cost += 0.25 * _spine_aggregate_weight(active, root_id)
    return cost


def ina_cost(root_type: str, job: Job) -> float:
    base = 2.0 if root_type == "spine" else 1.0
    if job.predicted_total_gpu >= job.total_gpu and job.predicted_total_gpu > 0:
        base += 0.001 * job.predicted_total_gpu
    return base


def _used_gpus_at(entries: Iterable[ScheduleEntry], jobs_by_id: dict[int, Job], now: float, config: SchedulerConfig) -> dict[int, int]:
    used: dict[int, int] = {}
    for entry in entries:
        job = jobs_by_id.get(entry.job_id)
        if job is None:
            continue
        if entry.effective_start_sec <= now < entry_end(entry, jobs_by_id, config):
            gpw = gpu_per_worker(job, config)
            for worker in entry.worker_nodes:
                used[worker] = used.get(worker, 0) + gpw
    return used


def _capacity_aware_workers(preferred: Iterable[int], job: Job, used_gpus: dict[int, int], config: SchedulerConfig) -> tuple[int, ...]:
    workers: list[int] = []
    tentative: dict[int, int] = {}
    gpw = gpu_per_worker(job, config)

    def try_host(host: int) -> bool:
        normalized = host % config.hosts
        used = used_gpus.get(normalized, 0) + tentative.get(normalized, 0)
        if used + gpw > config.gpus_per_host:
            return False
        workers.append(normalized)
        tentative[normalized] = tentative.get(normalized, 0) + gpw
        return len(workers) >= job.num_workers

    for host in preferred:
        if try_host(host):
            return tuple(workers)
    start = job.src_node % config.hosts
    for offset in range(config.hosts * 2):
        if try_host(start + offset):
            return tuple(workers)
    return tuple(workers)


def _workers_fit_interval(
    workers: tuple[int, ...],
    job: Job,
    start_sec: float,
    state: SchedulerState,
    config: SchedulerConfig,
) -> bool:
    jobs_by_id = {active.job_id: active for active in state.active_jobs}
    end_sec = start_sec + job.run_sec + config.aggregation_delay_sec + job.run_sec * max(0.0, config.aggregation_ratio)
    times = {start_sec}
    for entry in state.active_entries:
        active_job = jobs_by_id.get(entry.job_id)
        if active_job is None:
            continue
        active_end = entry_end(entry, jobs_by_id, config)
        if entry.effective_start_sec < end_sec and start_sec < active_end:
            times.add(max(start_sec, entry.effective_start_sec))
            times.add(min(end_sec, active_end))
    candidate_gpw = gpu_per_worker(job, config)
    candidate_usage: dict[int, int] = {}
    for worker in workers:
        candidate_usage[worker] = candidate_usage.get(worker, 0) + candidate_gpw
    for now in times:
        used = _used_gpus_at(state.active_entries, jobs_by_id, now, config)
        for worker, gpus in candidate_usage.items():
            if used.get(worker, 0) + gpus > config.gpus_per_host:
                return False
    return True


def _first_fit_preferred(job: Job, config: SchedulerConfig) -> list[int]:
    return [(job.src_node + offset) % config.hosts for offset in range(config.hosts)]


def _trace_preferred(job: Job, config: SchedulerConfig) -> list[int]:
    return [worker % config.hosts for worker in job.worker_nodes] if job.worker_nodes else _first_fit_preferred(job, config)


def _least_loaded_rack_preferred(job: Job, state: SchedulerState, config: SchedulerConfig) -> list[int]:
    jobs_by_id = {active.job_id: active for active in state.active_jobs}
    leaf_load = [0.0 for _ in range(config.leafs)]
    active_jobs_by_id = {job.job_id: job for job in state.active_jobs}
    for entry in state.active_entries:
        job_for_entry = active_jobs_by_id.get(entry.job_id)
        if job_for_entry is None:
            continue
        if entry.effective_start_sec <= state.current_time_sec < entry_end(entry, active_jobs_by_id, config):
            per_worker = job_for_entry.rate_gbps / max(1, len(entry.worker_nodes))
            for worker in entry.worker_nodes:
                leaf_load[leaf_of_host(worker, config)] += per_worker
    leaf_order = list(range(config.leafs))
    first_leaf = leaf_of_host(job.src_node, config)
    leaf_order.sort(key=lambda leaf: (leaf_load[leaf], 0 if leaf == first_leaf else 1, leaf))
    hosts_per_leaf = max(1, config.hosts // config.leafs)
    preferred: list[int] = []
    for leaf in leaf_order:
        begin = leaf * hosts_per_leaf
        preferred.extend(range(begin, min(config.hosts, begin + hosts_per_leaf)))
    return preferred


def generate_candidates(job: Job, state: SchedulerState, config: SchedulerConfig) -> list[ScheduleEntry]:
    jobs_by_id = {active.job_id: active for active in state.active_jobs}
    used_gpus = _used_gpus_at(state.active_entries, jobs_by_id, state.current_time_sec, config)
    starts = [max(job.submit_sec, state.current_time_sec)]
    entries: list[ScheduleEntry] = []
    seen: set[tuple[tuple[int, ...], str, int]] = set()
    preferences = [_trace_preferred(job, config), _first_fit_preferred(job, config), _least_loaded_rack_preferred(job, state, config)]
    for preferred in preferences:
        workers = _capacity_aware_workers(preferred, job, used_gpus, config)
        if len(workers) < job.num_workers:
            continue
        if not _workers_fit_interval(workers, job, starts[0], state, config):
            continue
        worker_leafs = {leaf_of_host(worker, config) for worker in workers}
        root_options: list[tuple[str, int]] = []
        if len(worker_leafs) == 1:
            root_options.append(("leaf", next(iter(worker_leafs))))
        root_options.extend(("spine", spine) for spine in range(config.spines))
        for root_type, root_id in root_options:
            key = (workers, root_type, root_id)
            if key in seen:
                continue
            seen.add(key)
            c_place = placement_cost(workers, config)
            c_route = routing_cost(workers, root_type, root_id, state, config)
            if root_type == "spine":
                c_route += _spine_tie_break(job.job_id, root_id)
            c_ina = ina_cost(root_type, job)
            total = config.alpha_placement * c_place + config.beta_routing * c_route + config.gamma_ina * c_ina
            priority = config.priority_levels - 1 if job.confidence >= 0.0 else 0
            entries.append(
                ScheduleEntry(
                    job_id=job.job_id,
                    action="DEPLOY",
                    effective_start_sec=starts[0],
                    worker_nodes=workers,
                    ina_root_type=root_type,
                    ina_root_id=root_id,
                    priority_level=priority,
                    tos=priority_tos(priority, config),
                    decision="CANDIDATE",
                    confidence=job.confidence,
                    placement_cost=c_place,
                    routing_cost=c_route,
                    ina_cost=c_ina,
                    total_cost=total,
                    admission_delay_sec=max(0.0, starts[0] - job.submit_sec),
                )
            )
    return sorted(entries, key=lambda entry: (entry.total_cost, entry.priority_level * -1, entry.ina_root_type, entry.ina_root_id))


def validate_schedule(entries: list[ScheduleEntry], jobs: list[Job], config: SchedulerConfig) -> None:
    jobs_by_id = {job.job_id: job for job in jobs}
    seen_jobs: set[int] = set()
    for entry in entries:
        job = jobs_by_id.get(entry.job_id)
        if job is None:
            raise ValueError(f"schedule references unknown job_id={entry.job_id}")
        if entry.action not in {"DEPLOY", "DELAY"}:
            raise ValueError(f"job_id={entry.job_id} has invalid action={entry.action}")
        if entry.effective_start_sec < 0.0:
            raise ValueError(f"job_id={entry.job_id} has negative effective_start_sec")
        if len(entry.worker_nodes) != job.num_workers:
            raise ValueError(f"job_id={entry.job_id} has {len(entry.worker_nodes)} workers, expected {job.num_workers}")
        for worker in entry.worker_nodes:
            if worker < 0 or worker >= config.hosts:
                raise ValueError(f"job_id={entry.job_id} has out-of-range worker={worker}")
        if entry.ina_root_type == "leaf" and not (0 <= entry.ina_root_id < config.leafs):
            raise ValueError(f"job_id={entry.job_id} has out-of-range leaf root={entry.ina_root_id}")
        if entry.ina_root_type == "spine" and not (0 <= entry.ina_root_id < config.spines):
            raise ValueError(f"job_id={entry.job_id} has out-of-range spine root={entry.ina_root_id}")
        if entry.ina_root_type == "host" and not (0 <= entry.ina_root_id < config.hosts):
            raise ValueError(f"job_id={entry.job_id} has out-of-range host root={entry.ina_root_id}")
        if entry.ina_root_type not in {"leaf", "spine", "host"}:
            raise ValueError(f"job_id={entry.job_id} has invalid ina_root_type={entry.ina_root_type}")
        if entry.job_id in seen_jobs:
            raise ValueError(f"duplicate schedule entry for job_id={entry.job_id}")
        seen_jobs.add(entry.job_id)

    for (root_type, root_id), intervals in ina_reservations(entries, jobs_by_id, config).items():
        overflow = ina_slot_overflow(intervals)
        if overflow is not None:
            raise ValueError(f"INA state capacity exceeded at t={overflow / 1e9:.9f} root={root_type}_{root_id}")

    times = sorted({entry.effective_start_sec for entry in entries} | {entry_end(entry, jobs_by_id, config) for entry in entries})
    for now in times:
        used: dict[int, int] = {}
        for entry in entries:
            job = jobs_by_id[entry.job_id]
            if entry.effective_start_sec <= now < entry_end(entry, jobs_by_id, config):
                gpw = gpu_per_worker(job, config)
                for worker in entry.worker_nodes:
                    used[worker] = used.get(worker, 0) + gpw
                    if used[worker] > config.gpus_per_host:
                        raise ValueError(f"GPU capacity exceeded at t={now:.6f} host={worker}")


SCHEDULE_FIELDS = [
    "job_id",
    "action",
    "effective_start_sec",
    "worker_nodes",
    "ina_root_type",
    "ina_root_id",
    "priority_level",
    "tos",
    "decision",
    "confidence",
    "placement_cost",
    "routing_cost",
    "ina_cost",
    "total_cost",
    "admission_delay_sec",
]


def schedule_row(entry: ScheduleEntry) -> dict[str, str]:
    row = asdict(entry)
    row["worker_nodes"] = worker_string(entry.worker_nodes)
    for key in ("effective_start_sec", "confidence", "placement_cost", "routing_cost", "ina_cost", "total_cost", "admission_delay_sec"):
        # Preserve release-boundary timing exactly across CSV replay. Fixed
        # decimal rounding can turn a valid back-to-back reservation into an
        # apparent GPU overlap after the schedule is reloaded.
        row[key] = repr(float(row[key]))
    row["tos"] = str(int(row["tos"]))
    return {key: str(row[key]) for key in SCHEDULE_FIELDS}


def write_schedule(path: Path, entries: list[ScheduleEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCHEDULE_FIELDS)
        writer.writeheader()
        for entry in entries:
            writer.writerow(schedule_row(entry))


def read_schedule(path: Path) -> list[ScheduleEntry]:
    """Load a schedule CSV produced by :func:`write_schedule`."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    entries: list[ScheduleEntry] = []
    for row in rows:
        try:
            entries.append(
                ScheduleEntry(
                    job_id=int(row["job_id"]),
                    action=row["action"],
                    effective_start_sec=float(row["effective_start_sec"]),
                    worker_nodes=parse_node_list(row["worker_nodes"]),
                    ina_root_type=row["ina_root_type"],
                    ina_root_id=int(row["ina_root_id"]),
                    priority_level=int(row["priority_level"]),
                    tos=int(row["tos"]),
                    decision=row["decision"],
                    confidence=float(row["confidence"]),
                    placement_cost=float(row["placement_cost"]),
                    routing_cost=float(row["routing_cost"]),
                    ina_cost=float(row["ina_cost"]),
                    total_cost=float(row["total_cost"]),
                    admission_delay_sec=float(row["admission_delay_sec"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid schedule row in {path}: {row}") from exc
    return entries


def write_solver_metadata(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"mode": "unknown", "status": "NO_ROWS"}]
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def clone_entry(entry: ScheduleEntry, **updates: object) -> ScheduleEntry:
    data = asdict(entry)
    data.update(updates)
    if isinstance(data["worker_nodes"], list):
        data["worker_nodes"] = tuple(data["worker_nodes"])
    return ScheduleEntry(**data)
