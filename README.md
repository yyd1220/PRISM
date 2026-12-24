# PRISM Paper Artifact

This artifact reproduces the TCP packet-level evaluation reported in the PRISM
paper: seven-policy main comparisons, 20-job fabric-pressure points, and the
prediction-availability ablation. It uses an external NS-3 source tree and a
derived 80-job GPU-only Lingjun trace bundled in `traces/`.

## Requirements

- Python 3.10+
- An already configured NS-3 tree with the `ns3` launcher
- `pip install -r requirements.txt`

The default reproduction does not require Gurobi. It validates and replays the
paper's committed RollingHorizonPRISM schedules from `schedules/rolling_horizon/`.
Each schedule has a matching per-event solver metadata CSV in the same directory.
Gurobi is needed only with `--solve-rh` to regenerate those schedules.

RollingHorizonPRISM allows two aggregation-state slots per leaf or spine INA
root. A job occupies one slot from its planned start through its planned return
phase. The optimizer and fallback respect this limit. The runner checks bundled
and external RollingHorizonPRISM schedules against the same limit before replay.
Slots represent planned concurrent aggregation contexts in the simulator.

## Run

From this directory, run:

```bash
python -m pip install -r requirements.txt
python scripts/run_paper_experiments.py --ns3-root /path/to/ns-3 all
python scripts/generate_paper_figures.py
```

The first command installs `scratch/prism-macrobenchmark.cc` into the given
NS-3 tree and builds it. Fresh CSVs, per-policy logs, and reports are written
to `results/`; `figures/` receives editable PDF/SVG plus PNG previews for the
main comparison, JCT ECDF, and prediction-availability figures.

Run one experiment family with `main`, `bandwidth`, or `prediction` in place
of `all`. Add `--skip-build` after the NS-3 binary has been built. Add
`--solve-rh` only on a machine with licensed Gurobi installed.

## Paper Mapping

- `main`: 20/40/80-job TCP replay. The 40- and 80-job runs generate the
  seven-policy result and JCT ECDF figures. `CruxLite`, `VarysLite`,
  `RapierLite`, and `TiresiasLite` are paper-inspired implementations, not
  official reproductions.
- `bandwidth`: 20-job PRISM/Crux sweep at 225 Mbps, 500 Mbps, 1 Gbps, and
  2 Gbps, matching the fabric-capacity values stated in the evaluation. Its
  paper configuration uses `confidenceThreshold=0.2`.
- `prediction`: matched PRISM versus `PRISMNoPrediction` runs at 20/40/80
  jobs. JCT figure points use the common completed-job cohort; WGP uses each
  policy's completed-job aggregate.

This is a trace-driven NS-3 TCP replay artifact. It does not claim a complete
production control plane, a physical INA implementation, or an official
reproduction of the paper-inspired baseline systems.
