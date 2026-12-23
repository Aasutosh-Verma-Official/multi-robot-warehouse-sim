"""Run the complete 240 Hz warehouse benchmark, generate 300 DPI plots, and render demo MP4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from multi_robot_warehouse.benchmark import run_full_benchmark
from multi_robot_warehouse.plots import (
    plot_fleet_coordination_comparison,
    plot_task_allocation_and_throughput,
    plot_warehouse_benchmark_summary,
)
from multi_robot_warehouse.video import render_demo_video
from multi_robot_warehouse.warehouse import build_default_warehouse


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-Robot Warehouse Fleet benchmark and media pipeline.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for order waves.")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory.")
    parser.add_argument("--skip-video", action="store_true", help="Skip MP4 demo video rendering.")
    parser.add_argument("--crf", type=int, default=28, help="FFmpeg libx264 CRF value.")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    wh = build_default_warehouse()
    payload, sim_results = run_full_benchmark(out_dir, seed=args.seed)

    plot_fleet_coordination_comparison(wh, sim_results, out_dir / "fleet_coordination_comparison.png")
    plot_task_allocation_and_throughput(payload, sim_results, out_dir / "task_allocation_and_throughput.png")
    plot_warehouse_benchmark_summary(payload, out_dir / "warehouse_benchmark_summary.png")

    summary = {"benchmark_json": str(out_dir / "benchmark_results.json")}
    if not args.skip_video:
        vid_info = render_demo_video(
            wh,
            payload,
            out_dir / "multi_robot_warehouse_demo.mp4",
            seed=args.seed,
            fps=20,
            crf=args.crf,
        )
        summary["video"] = vid_info

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
