"""Task allocation algorithms: Hungarian optimal bipartite matching vs. Nearest-Neighbor Greedy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .warehouse import GridCell, Order, WarehouseMap


@dataclass(frozen=True)
class AssignmentResult:
    """Result of assigning a wave of orders to the AMR fleet."""

    method: str
    robot_to_order: Dict[int, Order]
    approach_distances: Dict[int, int]
    delivery_distances: Dict[int, int]
    total_distances: Dict[int, int]
    total_approach_distance: int
    total_fleet_distance: int
    max_robot_distance: int
    workload_std: float


def compute_cost_matrix(
    warehouse: WarehouseMap,
    robot_positions: Sequence[GridCell],
    orders: Sequence[Order],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact shortest-path approach, delivery, and total cost matrices (N x M)."""
    n_robots = len(robot_positions)
    n_orders = len(orders)
    approach = np.zeros((n_robots, n_orders), dtype=np.int64)
    delivery = np.zeros((n_robots, n_orders), dtype=np.int64)

    for i, r_pos in enumerate(robot_positions):
        dists_from_r = warehouse.bfs_distances(r_pos)
        for j, order in enumerate(orders):
            approach[i, j] = dists_from_r[order.pickup]
            delivery[i, j] = warehouse.shortest_path_length(order.pickup, order.dropoff)

    total = approach + delivery
    return approach, delivery, total


def _build_result(
    method: str,
    pairs: List[Tuple[int, int]],
    orders: Sequence[Order],
    approach: np.ndarray,
    delivery: np.ndarray,
) -> AssignmentResult:
    robot_to_order: Dict[int, Order] = {}
    approach_d: Dict[int, int] = {}
    delivery_d: Dict[int, int] = {}
    total_d: Dict[int, int] = {}

    for r_idx, o_idx in pairs:
        robot_to_order[r_idx] = orders[o_idx]
        a = int(approach[r_idx, o_idx])
        d = int(delivery[r_idx, o_idx])
        approach_d[r_idx] = a
        delivery_d[r_idx] = d
        total_d[r_idx] = a + d

    totals_arr = np.array(list(total_d.values()), dtype=np.float64)
    return AssignmentResult(
        method=method,
        robot_to_order=robot_to_order,
        approach_distances=approach_d,
        delivery_distances=delivery_d,
        total_distances=total_d,
        total_approach_distance=int(sum(approach_d.values())),
        total_fleet_distance=int(sum(total_d.values())),
        max_robot_distance=int(max(total_d.values())) if total_d else 0,
        workload_std=float(np.std(totals_arr)) if len(totals_arr) else 0.0,
    )


def assign_hungarian(
    warehouse: WarehouseMap,
    robot_positions: Sequence[GridCell],
    orders: Sequence[Order],
) -> AssignmentResult:
    """Global minimum-cost bipartite matching via the Hungarian algorithm."""
    approach, delivery, total = compute_cost_matrix(warehouse, robot_positions, orders)
    row_ind, col_ind = linear_sum_assignment(total)
    pairs = [(int(r), int(c)) for r, c in zip(row_ind, col_ind)]
    return _build_result("hungarian", pairs, orders, approach, delivery)


def assign_greedy(
    warehouse: WarehouseMap,
    robot_positions: Sequence[GridCell],
    orders: Sequence[Order],
) -> AssignmentResult:
    """Sequential nearest-neighbor greedy assignment in robot ID order."""
    approach, delivery, total = compute_cost_matrix(warehouse, robot_positions, orders)
    n_robots, n_orders = total.shape
    used_orders = set()
    pairs: List[Tuple[int, int]] = []

    for r_idx in range(n_robots):
        best_o = -1
        best_cost = 10**9
        for o_idx in range(n_orders):
            if o_idx in used_orders:
                continue
            # Greedy nearest pickup (tie-break by total distance)
            cost = int(approach[r_idx, o_idx]) * 1000 + int(total[r_idx, o_idx])
            if cost < best_cost:
                best_cost = cost
                best_o = o_idx
        if best_o >= 0:
            used_orders.add(best_o)
            pairs.append((r_idx, best_o))

    return _build_result("greedy", pairs, orders, approach, delivery)
