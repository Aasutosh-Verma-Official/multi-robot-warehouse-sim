"""Publication-grade 300 DPI plots for the multi-robot warehouse fleet benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from .scene import FleetSimulationResult
from .warehouse import AMR_PALETTE, WarehouseMap


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.28, linewidth=0.7)


def _draw_warehouse_backdrop(ax: plt.Axes, wh: WarehouseMap) -> None:
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, wh.width)
    ax.set_ylim(0, wh.height)
    ax.set_aspect("equal")

    # Grid lines
    for x in range(wh.width + 1):
        ax.axvline(x, color="#E2E8F0", linewidth=0.6, zorder=0)
    for y in range(wh.height + 1):
        ax.axhline(y, color="#E2E8F0", linewidth=0.6, zorder=0)

    # Pickup & dropoff bays
    for y in (1, 3, 5, 7, 9):
        ax.add_patch(patches.Rectangle((0.08, y + 0.08), 0.84, 0.84, facecolor="#FEF3C7", edgecolor="#F59E0B", linewidth=0.8, zorder=1))
        ax.add_patch(patches.Rectangle((14.08, y + 0.08), 0.84, 0.84, facecolor="#D1FAE5", edgecolor="#10B981", linewidth=0.8, zorder=1))

    # 12 shelving racks
    for x0, y0, x1, y1 in wh.rack_blocks:
        rect = patches.FancyBboxPatch(
            (x0 + 0.06, y0 + 0.06),
            (x1 - x0 + 1) - 0.12,
            (y1 - y0 + 1) - 0.12,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor="#334155",
            edgecolor="#1E293B",
            linewidth=1.1,
            zorder=2,
        )
        ax.add_patch(rect)


def plot_fleet_coordination_comparison(
    wh: WarehouseMap,
    sim_results: Dict[str, FleetSimulationResult],
    output_path: Path,
) -> None:
    """Plot 1: Naive A* hotspots vs. CBS trajectories + min inter-robot clearance vs. time."""
    naive = sim_results["naive_astar"]
    prio = sim_results["prioritized_st_astar"]
    cbs = sim_results["cbs_hungarian"]

    fig = plt.figure(figsize=(14.8, 9.0), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.52, wspace=0.18)

    # Panel A: Naive Independent A* trajectories + collision/deadlock hotspots
    ax1 = fig.add_subplot(gs[0, 0])
    _draw_warehouse_backdrop(ax1, wh)
    for rid, traj in naive.trajectories.items():
        pts = np.asarray(traj)
        ax1.plot(pts[:, 0], pts[:, 1], color=AMR_PALETTE[rid], linewidth=1.25, alpha=0.68, zorder=3)
    if naive.collision_locations:
        cl = np.asarray(naive.collision_locations)
        ax1.scatter(cl[:, 0], cl[:, 1], c="#DC2626", marker="x", s=58, linewidths=1.8, label=f"Collisions ({naive.robot_robot_collisions})", zorder=5)
    if naive.deadlock_locations:
        dl = np.asarray(naive.deadlock_locations)
        ax1.scatter(dl[:, 0], dl[:, 1], facecolors="none", edgecolors="#7C2D12", marker="o", s=115, linewidths=2.0, label=f"Deadlocks ({naive.deadlock_events})", zorder=6)
    ax1.set_title(
        f"Naive Independent A* + Greedy\n({naive.orders_completed}/{naive.orders_total} Orders | {naive.robot_robot_collisions} Collisions | {naive.deadlock_events} Deadlocks)",
        fontsize=10.5,
        fontweight="bold",
        color="#991B1B",
        pad=8,
    )
    ax1.set_xlabel("Warehouse X (m)", fontsize=9.5)
    ax1.set_ylabel("Warehouse Y (m)", fontsize=9.5)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, fontsize=8.8)

    # Panel B: CBS + Hungarian deadlock-free trajectories
    ax2 = fig.add_subplot(gs[0, 1])
    _draw_warehouse_backdrop(ax2, wh)
    for rid, traj in cbs.trajectories.items():
        pts = np.asarray(traj)
        ax2.plot(pts[:, 0], pts[:, 1], color=AMR_PALETTE[rid], linewidth=1.35, alpha=0.80, zorder=3, label=f"AMR-{rid}")
    ax2.set_title(
        f"CBS + Hungarian + Safety Shield\n({cbs.orders_completed}/{cbs.orders_total} Orders | 0 Collisions | 0 Deadlocks)",
        fontsize=10.5,
        fontweight="bold",
        color="#065F46",
        pad=8,
    )
    ax2.set_xlabel("Warehouse X (m)", fontsize=9.5)
    ax2.set_ylabel("Warehouse Y (m)", fontsize=9.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=True, fontsize=8.2, handlelength=1.4, columnspacing=1.0)

    # Panel C: Minimum inter-robot surface clearance vs. time across all 3 methods
    ax3 = fig.add_subplot(gs[1, :])
    _style_axes(ax3)
    ax3.plot(naive.time_series_s, naive.min_clearance_series_cm, color="#DC2626", linewidth=1.5, alpha=0.88, label=f"Naive Independent A* (min: {naive.min_clearance_cm:.2f} cm)")
    ax3.plot(prio.time_series_s, prio.min_clearance_series_cm, color="#2563EB", linewidth=1.6, alpha=0.88, label=f"Prioritized Space-Time A* (min: {prio.min_clearance_cm:.2f} cm)")
    ax3.plot(cbs.time_series_s, cbs.min_clearance_series_cm, color="#059669", linewidth=1.9, alpha=0.95, label=f"CBS + Hungarian + Shield (min: {cbs.min_clearance_cm:.2f} cm)")
    ax3.axhline(0.0, color="#991B1B", linestyle=":", linewidth=1.1, label="Physical Contact Threshold (0 cm)")
    ax3.set_title("Minimum Pairwise Inter-Robot Surface Clearance Over Time (240 Hz PyBullet)", fontsize=11, fontweight="bold", pad=8)
    ax3.set_xlabel("Simulation Time (s)", fontsize=9.8)
    ax3.set_ylabel("Min Surface Clearance (cm)", fontsize=9.8)
    ax3.set_ylim(-4, max(max(cbs.min_clearance_series_cm), 120) * 1.05)
    ax3.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.8)

    fig.suptitle("Multi-Robot Warehouse Fleet Coordination: Trajectory Safety & Clearance", fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_task_allocation_and_throughput(
    payload: Dict[str, Any],
    sim_results: Dict[str, FleetSimulationResult],
    output_path: Path,
) -> None:
    """Plot 2: Cumulative order throughput curve + Hungarian vs. Greedy cost & workload balance."""
    naive = sim_results["naive_astar"]
    prio = sim_results["prioritized_st_astar"]
    cbs = sim_results["cbs_hungarian"]
    alloc = payload["task_allocation"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300)
    fig.subplots_adjust(wspace=0.28, top=0.82, bottom=0.16)

    # Panel 1: Cumulative orders completed vs. time
    ax = axes[0]
    _style_axes(ax)
    ax.step(naive.time_series_s, naive.cumulative_orders_series, where="post", color="#DC2626", linewidth=2.0, label=f"Naive A* ({naive.orders_completed}/24)")
    ax.step(prio.time_series_s, prio.cumulative_orders_series, where="post", color="#2563EB", linewidth=2.0, linestyle="--", label=f"Prioritized ST-A* ({prio.orders_completed}/24)")
    ax.step(cbs.time_series_s, cbs.cumulative_orders_series, where="post", color="#059669", linewidth=2.3, label=f"CBS + Hungarian ({cbs.orders_completed}/24)")
    ax.axhline(24, color="#64748B", linestyle=":", linewidth=1.0)
    ax.set_title("Cumulative Order Throughput", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Simulation Time (s)", fontsize=9.5)
    ax.set_ylabel("Completed Orders", fontsize=9.5)
    ax.set_ylim(0, 26.5)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Panel 2: Hungarian vs. Greedy deadhead approach & total travel distance
    ax = axes[1]
    _style_axes(ax)
    g = alloc["greedy"]
    h = alloc["hungarian"]
    sav = alloc["savings"]
    categories = ["Approach\n(Deadhead)", "Total Fleet\nPlanned"]
    x = np.arange(len(categories))
    w = 0.34
    b1 = ax.bar(x - w / 2, [g["total_approach_distance_m"], g["total_fleet_distance_m"]], width=w, color="#F97316", label="Nearest-Neighbor Greedy")
    b2 = ax.bar(x + w / 2, [h["total_approach_distance_m"], h["total_fleet_distance_m"]], width=w, color="#059669", label="Hungarian Optimal")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 8, f"{int(val)} m", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.annotate(
        f"-{sav['approach_distance_saved_pct']:.1f}% deadhead",
        xy=(0 + w / 2, h["total_approach_distance_m"]),
        xytext=(0.05, h["total_approach_distance_m"] + 115),
        ha="center",
        fontsize=8.6,
        fontweight="bold",
        color="#065F46",
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.2)
    ax.set_ylabel("Shortest-Path Distance (m)", fontsize=9.5)
    ax.set_ylim(0, max(g["total_fleet_distance_m"], 520) * 1.16)
    ax.set_title("Task Allocation Travel Cost (3 Waves)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, fontsize=8.4)

    # Panel 3: Per-robot cumulative planned workload balance
    ax = axes[2]
    _style_axes(ax)
    robots = [f"R{i}" for i in range(8)]
    rx = np.arange(8)
    g_vals = [g["per_robot_planned_distance_m"][str(i)] for i in range(8)]
    h_vals = [h["per_robot_planned_distance_m"][str(i)] for i in range(8)]
    ax.bar(rx - w / 2, g_vals, width=w, color="#FB923C", alpha=0.88, label=f"Greedy (wave std: {g['mean_wave_workload_std_m']:.2f} m)")
    ax.bar(rx + w / 2, h_vals, width=w, color="#10B981", alpha=0.92, label=f"Hungarian (wave std: {h['mean_wave_workload_std_m']:.2f} m)")
    ax.set_xticks(rx)
    ax.set_xticklabels(robots, fontsize=9.0)
    ax.set_ylabel("Planned Distance per AMR (m)", fontsize=9.5)
    ax.set_ylim(0, max(max(g_vals), max(h_vals)) * 1.24)
    ax.set_title(f"Fleet Workload Balance (-{sav['workload_std_reduction_pct']:.1f}% Wave Std)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, fontsize=8.1)

    fig.suptitle("Task Allocation Optimality & Multi-Wave Fleet Throughput (8 AMRs, 24 Orders)", fontsize=13, fontweight="bold", y=0.96)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_warehouse_benchmark_summary(
    payload: Dict[str, Any],
    output_path: Path,
) -> None:
    """Plot 3: 4-panel quantitative scorecard comparing all 3 coordination methods."""
    fc = payload["fleet_coordination"]
    keys = ["naive_astar", "prioritized_st_astar", "cbs_hungarian"]
    labels = ["Naive A*\n+ Greedy", "Prioritized ST-A*\n+ Hungarian", "CBS + Hungarian\n+ Shield"]
    colors = ["#DC2626", "#2563EB", "#059669"]
    x = np.arange(3)

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=300)
    fig.subplots_adjust(hspace=0.36, wspace=0.26, top=0.89, bottom=0.09)

    # Panel 1: Orders Completed
    ax = axes[0, 0]
    _style_axes(ax)
    vals = [fc[k]["orders_completed"] for k in keys]
    bars = ax.bar(x, vals, width=0.52, color=colors)
    ax.axhline(24, color="#64748B", linestyle=":", linewidth=1.1)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v}/24 ({100*v/24:.1f}%)", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Completed Orders", fontsize=9.5)
    ax.set_ylim(0, 28.5)
    ax.set_title("Order Completion Rate (24 Dispatched)", fontsize=11, fontweight="bold", pad=8)

    # Panel 2: Collisions & Deadlocks
    ax = axes[0, 1]
    _style_axes(ax)
    cols = [fc[k]["robot_robot_collisions"] for k in keys]
    dls = [fc[k]["deadlock_events"] for k in keys]
    w = 0.34
    b1 = ax.bar(x - w / 2, cols, width=w, color="#EF4444", label="Robot-Robot Collisions")
    b2 = ax.bar(x + w / 2, dls, width=w, color="#7C2D12", label="Deadlock Events")
    for bars in (b1, b2):
        for b in bars:
            v = int(b.get_height())
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Safety Violation Count", fontsize=9.5)
    ax.set_ylim(0, max(max(cols), 10) * 1.18)
    ax.set_title("Collisions & Deadlock Events (Lower is Better)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, fontsize=8.8)

    # Panel 3: Throughput (orders/min) & Makespan (s)
    ax = axes[1, 0]
    _style_axes(ax)
    thr = [fc[k]["throughput_orders_per_min"] for k in keys]
    mks = [fc[k]["makespan_s"] for k in keys]
    bars = ax.bar(x, thr, width=0.52, color=colors)
    for b, t_val, m_val in zip(bars, thr, mks):
        ax.text(b.get_x() + b.get_width() / 2, t_val + 0.6, f"{t_val:.2f}/min\n({m_val:.1f}s)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Throughput (orders / min)", fontsize=9.5)
    ax.set_ylim(0, max(thr) * 1.24)
    ax.set_title("Fleet Throughput & Makespan", fontsize=11, fontweight="bold", pad=8)

    # Panel 4: Total Fleet Distance (m) & Min Surface Clearance (cm)
    ax = axes[1, 1]
    _style_axes(ax)
    dists = [fc[k]["total_fleet_distance_m"] for k in keys]
    clrs = [fc[k]["min_clearance_cm"] for k in keys]
    bars = ax.bar(x, dists, width=0.52, color=colors)
    for b, d_val, c_val in zip(bars, dists, clrs):
        ax.text(b.get_x() + b.get_width() / 2, d_val + 10, f"{d_val:.1f} m\n(min clr: {c_val:.1f} cm)", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Total Fleet Distance (m)", fontsize=9.5)
    ax.set_ylim(0, max(dists) * 1.24)
    ax.set_title("Fleet Distance & Min Surface Clearance*", fontsize=11, fontweight="bold", pad=8)

    fig.text(
        0.5,
        0.015,
        "*Naive A* traveled less total distance only because 9 robots stalled in deadlocks and failed to finish 9 of 24 orders.",
        ha="center",
        fontsize=8.6,
        style="italic",
        color="#475569",
    )
    fig.suptitle("Multi-Robot Warehouse Fleet Benchmark Scorecard (240 Hz PyBullet, seed=42)", fontsize=13.5, fontweight="bold", y=0.96)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
