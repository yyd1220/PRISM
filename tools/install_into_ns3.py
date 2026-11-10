#!/usr/bin/env python3
"""Install PRISM scratch simulation into an ns-3 tree."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy PRISM NS-3 scratch code into an ns-3 tree.")
    parser.add_argument("--ns3-root", required=True, help="Path to an ns-3 source tree.")
    parser.add_argument(
        "--name",
        default="prism-macrobenchmark.cc",
        help="Destination scratch filename.",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parents[1]
    src = here / "scratch" / "prism-macrobenchmark.cc"
    ns3_root = Path(args.ns3_root).resolve()
    scratch_dir = ns3_root / "scratch"
    dst = scratch_dir / args.name

    if not src.exists():
        raise SystemExit(f"source file not found: {src}")
    if not ns3_root.exists():
        raise SystemExit(f"ns-3 root not found: {ns3_root}")
    if not (ns3_root / "ns3").exists():
        raise SystemExit(f"{ns3_root} does not look like an ns-3 tree; missing ./ns3")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Installed {src} -> {dst}")
    print("Next: cd to the ns-3 tree, run './ns3 configure', './ns3 build', then './ns3 run prism-macrobenchmark -- --help'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
