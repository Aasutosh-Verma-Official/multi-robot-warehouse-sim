"""Run the full 240 Hz PyBullet warehouse fleet benchmark and export JSON results."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .allocator import assign_greedy, assign_hungarian
from .scene import FleetSimulationResult, run_fleet_simulation
from .warehouse import build_default_warehouse, generate_order_waves


def run_allocation_benchmark(seed: int = 42) -> Dict[str, Any]:
    """Compare Hungarian optimal matching vs. Nearest-Neighbor Greedy across all 3 order waves."""
    wh = build_default_warehouse()
    waves = generate_order_waves(wh, num_robots=8, num_waves=3, seed=seed)

    results: Dict[str, Any] = {}
    for method_name, fn in (("greedy", assign_greedy), ("hungarian", assign_hungarian)):
        pos = list(wh.start_cells)
        wave_rows = []
        tot_approach = 0
        tot_delivery = 0
        tot_fleet = 0
        per_robot_totals = np.zeros(len(pos), dtype=np.float64)
        stds = []

        for w in waves:
            ar = fn(wh, pos, w.orders)
            tot_approach += ar.total_approach_distance
            tot_delivery += sum(ar.delivery_distances.values())
            tot_fleet += ar.total_fleet_distance
            stds.append(ar.workload_std)
            for rid, dist in ar.total_distances.items():
                per_robot_totals[rid] += dist
            wave_rows.append(
                {
                    "wave_id": w.wave_id,
                    "approach_distance_m": ar.total_approach_distance,
                    "total_distance_m": ar.total_fleet_distance,
                    "max_robot_distance_m": ar.max_robot_distance,
                    "workload_std_m": round(ar.workload_std, 3),
                }
            )
            pos = [ar.robot_to_order[i].dropoff for i in range(len(pos))]

        results[method_name] = {
            "total_approach_distance_m": int(tot_approach),
            "total_delivery_distance_m": int(tot_delivery),
            "total_fleet_distance_m": int(tot_fleet),
            "mean_wave_workload_std_m": round(float(np.mean(stds)), 3),
            "cumulative_workload_std_m": round(float(np.std(per_robot_totals)), 3),
            "per_robot_planned_distance_m": {
                str(i): round(float(per_robot_totals[i]), 2) for i in range(len(per_robot_totals))
            },
            "waves": wave_rows,
        }

    g = results["greedy"]
    h = results["hungarian"]
    results["savings"] = {
        "approach_distance_saved_m": g["total_approach_distance_m"] - h["total_approach_distance_m"],
        "approach_distance_saved_pct": round(
            100.0 * (g["total_approach_distance_m"] - h["total_approach_distance_m"]) / g["total_approach_distance_m"],
            2,
        ),
        "total_distance_saved_m": g["total_fleet_distance_m"] - h["total_fleet_distance_m"],
        "total_distance_saved_pct": round(
            100.0 * (g["total_fleet_distance_m"] - h["total_fleet_distance_m"]) / g["total_fleet_distance_m"],
            2,
        ),
        "workload_std_reduction_pct": round(
            100.0 * (g["mean_wave_workload_std_m"] - h["mean_wave_workload_std_m"]) / g["mean_wave_workload_std_m"],
            2,
        ),
    }
    return results


def run_full_benchmark(output_dir: Path, seed: int = 42) -> Tuple[Dict[str, Any], Dict[str, FleetSimulationResult]]:
    """Run allocation + 240 Hz PyBullet simulations for all 3 coordination methods."""
    output_dir.mkdir(parents=True, exist_ok=True)
    wh = build_default_warehouse()
    waves = generate_order_waves(wh, num_robots=8, num_waves=3, seed=seed)

    alloc_summary = run_allocation_benchmark(seed=seed)

    sim_results: Dict[str, FleetSimulationResult] = {}
    methods_summary: Dict[str, Any] = {}

    for method in ("naive_astar", "prioritized_st_astar", "cbs_hungarian"):
        res = run_fleet_simulation(wh, waves, method=method)
        sim_results[method] = res
        methods_summary[method] = {
            "label": res.label,
            "orders_total": res.orders_total,
            "orders_completed": res.orders_completed,
            "completion_rate_pct": round(100.0 * res.orders_completed / res.orders_total, 2),
            "makespan_s": round(res.makespan_s, 2),
            "throughput_orders_per_min": round(res.throughput_orders_per_min, 2),
            "total_fleet_distance_m": round(res.total_fleet_distance_m, 2),
            "per_robot_distance_m": res.per_robot_distance_m,
            "robot_robot_collisions": res.robot_robot_collisions,
            "deadlock_events": res.deadlock_events,
            "min_clearance_cm": round(res.min_clearance_cm, 2),
            "planner_solve_time_ms": round(res.planner_solve_time_ms, 2),
            "high_level_nodes": res.high_level_nodes,
            "planned_conflicts": res.planned_conflicts,
        }

    payload = {
        "config": {
            "warehouse_grid": f"{wh.width}x{wh.height}",
            "cell_size_m": wh.cell_size,
            "num_racks": len(wh.rack_blocks),
            "num_robots": len(wh.start_cells),
            "num_waves": len(waves),
            "orders_total": sum(len(w.orders) for w in waves),
            "physics_hz": 240,
            "seed": seed,
        },
        "task_allocation": alloc_summary,
        "fleet_coordination": methods_summary,
    }

    json_path = output_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, sim_results
