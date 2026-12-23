# Multi-Robot Warehouse Fleet & Deadlock-Free Coordination Suite

A 240 Hz PyBullet multi-agent robotics simulator for warehouse fleet dispatch, optimal task allocation, and deadlock-free Multi-Agent Path Finding (MAPF). Eight color-coded Autonomous Mobile Robots (AMRs) execute three back-to-back delivery waves (24 pickup-to-dropoff orders) across a 15 m x 11 m fulfillment warehouse with 12 shelving racks and narrow single-lane aisles.

![Warehouse Fleet Coordination Comparison](outputs/fleet_coordination_comparison.png)

## Why This Project Exists

Single-robot navigation fails to capture the hardest problem in warehouse robotics: narrow-aisle contention. When eight AMRs share 1-meter single-lane corridors and 4-way intersections, independent shortest-path planners send robots straight into head-on gridlocks and physical collisions.

This suite benchmarks three complete fleet coordination stacks on the exact same 240 Hz PyBullet rigid-body physics world and deterministic order stream (`seed=42`):

1. **Naive Independent A* + Greedy Assignment** (uncoordinated baseline)
2. **Prioritized Space-Time A* + Hungarian Assignment** (sequential reservation table)
3. **Conflict-Based Search (CBS) + Hungarian Assignment + Separation Safety Shield** (two-level optimal MAPF with continuous-time reciprocal separation)

## Verified 240 Hz PyBullet Benchmark (`seed=42`, 8 AMRs, 24 Orders)

### Fleet Coordination Comparison

| Method | Orders Completed | Makespan (s) | Throughput (orders/min) | Total Fleet Distance (m) | Robot-Robot Collisions | Deadlock Events | Min Surface Clearance (cm) | Planner Solve Time (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CBS + Hungarian + Safety Shield** | **24 / 24 (100.0%)** | **58.02** | **24.82** | **468.12** | **0** | **0** | **13.12** | 308.04 |
| Prioritized Space-Time A* + Hungarian | 24 / 24 (100.0%) | 58.02 | 24.82 | 474.01 | 0 | 0 | 12.29 | 3.40 |
| Naive Independent A* + Greedy | 15 / 24 (62.5%) | 62.59 | 14.38 | 398.16* | 37 | 9 | 0.00 | 3.03 |

**Naive Independent A* logged less total distance only because 9 robots stalled in aisle deadlocks and failed to finish 9 of 24 dispatched orders.*

### Task Allocation Comparison (Hungarian vs. Greedy across 3 Waves)

| Allocation Method | Deadhead Approach Distance (m) | Total Planned Fleet Distance (m) | Mean Wave Workload Std Dev (m) |
| --- | :---: | :---: | :---: |
| **Hungarian Optimal Bipartite Matching** | **95** (**-17.39%**) | **471** (**-4.07%**) | **2.163** (**-36.29%**) |
| Nearest-Neighbor Greedy | 115 | 491 | 3.395 |

![Task Allocation and Throughput](outputs/task_allocation_and_throughput.png)

![Warehouse Benchmark Scorecard](outputs/warehouse_benchmark_summary.png)

## Key Technical Highlights

- **3D PyBullet Multi-AMR Warehouse (`scene.py`, `amr_urdf.py`, `warehouse.py`):** Procedural URDF generator creates eight cylindrical-envelope AMRs (`r = 0.28 m`, `m = 18 kg`) with color-coded shells, LED status rings, directional bumpers, and dynamic pallet payloads that mount onto each lift deck between pickup and dropoff.
- **Exact Shortest-Path Cost Matrix & Hungarian Matching (`allocator.py`):** Computes true BFS grid distances around all 12 shelving racks and solves global minimum-cost bipartite matching via `scipy.optimize.linear_sum_assignment`.
- **Two-Phase Space-Time A* & Conflict-Based Search (`planner.py`):** Plans full `start -> pickup (dwell) -> dropoff` missions in `(x, y, phase, t)` space. High-level CBS branches on both vertex conflicts and head-on edge-swap conflicts to minimize global Sum-of-Costs.
- **Continuous-Time Minimum-Jerk Tracking & Separation Shield (`scene.py`):** Interpolates discrete space-time waypoints with quintic minimum-jerk profiles at 240 Hz and applies a pairwise reciprocal separation shield whenever inter-robot center distance drops below `0.72 m`.
- **Split-Screen Demo Video (`outputs/multi_robot_warehouse_demo.mp4`):** 1280x720 H.264 video pairing the 3D PyBullet isometric view with a live 2D overhead CBS dispatch map, robot load badges, and live clearance telemetry.

## Repository Structure

```text
multi-robot-warehouse-sim/
├── src/multi_robot_warehouse/
│   ├── __init__.py
│   ├── warehouse.py        # 15x11 grid, 12 racks, BFS distances, 3-wave order generator
│   ├── amr_urdf.py         # Procedural URDF builder for 8 color-coded AMRs
│   ├── allocator.py        # Hungarian optimal matching vs. Nearest-Neighbor Greedy
│   ├── planner.py          # Naive A*, Prioritized Space-Time A*, and Conflict-Based Search
│   ├── scene.py            # 240 Hz PyBullet simulation, contact/deadlock detection, safety shield
│   ├── benchmark.py        # Reproducible benchmark runner & JSON exporter
│   ├── plots.py            # 300 DPI publication-grade benchmark figures
│   └── video.py            # Split-screen 720p MP4 renderer (3D view + 2D dispatch HUD)
├── scripts/
│   └── run_all.py          # End-to-end CLI to run benchmark, plots, and demo video
├── tests/
│   └── test_warehouse_fleet.py
├── docs/
│   └── CONCEPTS_AND_MATH.md
├── outputs/
│   ├── benchmark_results.json
│   ├── fleet_coordination_comparison.png
│   ├── task_allocation_and_throughput.png
│   ├── warehouse_benchmark_summary.png
│   └── multi_robot_warehouse_demo.mp4
├── pyproject.toml
├── LICENSE
└── README.md
```

## Quick Start

### Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Run tests

```bash
pytest -v
```

### Reproduce full benchmark, plots, and 720p demo video

```bash
python scripts/run_all.py --seed 42
```

To regenerate only the JSON metrics and 300 DPI plots without re-encoding video:

```bash
python scripts/run_all.py --seed 42 --skip-video
```

## Further Reading

See [`docs/CONCEPTS_AND_MATH.md`](docs/CONCEPTS_AND_MATH.md) for step-by-step explanations of Hungarian bipartite matching, Space-Time A*, vertex vs. edge-swap conflicts, Conflict-Based Search, and continuous-time separation control.

## License

MIT License — Copyright (c) 2026 Aasutosh Verma. See [`LICENSE`](LICENSE).
