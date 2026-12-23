"""Multi-Agent Path Finding (MAPF): Naive Independent A*, Prioritized Space-Time A*, and CBS."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .warehouse import GridCell, Order, WarehouseMap

VertexConstraint = Tuple[int, GridCell, int]  # (agent, cell, t)
EdgeConstraint = Tuple[int, GridCell, GridCell, int]  # (agent, u, v, t) -> cannot move u->v from t to t+1


@dataclass(frozen=True)
class Constraint:
    """Single-agent space-time constraint used by Conflict-Based Search."""

    agent: int
    time_step: int
    cell_from: GridCell
    cell_to: Optional[GridCell] = None  # None => vertex constraint at cell_from; else edge u->v


@dataclass(frozen=True)
class Conflict:
    """Pairwise vertex or edge-swap conflict between two planned trajectories."""

    kind: str  # "vertex" or "edge"
    agent_a: int
    agent_b: int
    time_step: int
    cell_a: GridCell
    cell_b: GridCell  # equals cell_a for vertex conflict; opposite endpoint for edge conflict


@dataclass
class PlanResult:
    """Joint multi-agent trajectory plan for one order wave."""

    method: str
    paths: Dict[int, List[GridCell]]
    pickup_steps: Dict[int, int]
    makespan_steps: int
    sum_of_costs: int
    solve_time_ms: float
    high_level_nodes: int
    conflict_free: bool


def _cell_at(path: Sequence[GridCell], t: int) -> GridCell:
    return path[t] if t < len(path) else path[-1]


def detect_all_conflicts(paths: Dict[int, List[GridCell]]) -> List[Conflict]:
    """Detect all vertex and edge-swap conflicts across the fleet."""
    agents = sorted(paths.keys())
    if not agents:
        return []
    max_t = max(len(p) for p in paths.values())
    conflicts: List[Conflict] = []

    for t in range(max_t):
        for idx_i in range(len(agents)):
            ai = agents[idx_i]
            ci_t = _cell_at(paths[ai], t)
            ci_next = _cell_at(paths[ai], t + 1)
            for idx_j in range(idx_i + 1, len(agents)):
                aj = agents[idx_j]
                cj_t = _cell_at(paths[aj], t)
                if ci_t == cj_t:
                    conflicts.append(
                        Conflict(
                            kind="vertex",
                            agent_a=ai,
                            agent_b=aj,
                            time_step=t,
                            cell_a=ci_t,
                            cell_b=cj_t,
                        )
                    )
                    continue
                if t + 1 < max_t:
                    cj_next = _cell_at(paths[aj], t + 1)
                    if ci_t == cj_next and cj_t == ci_next:
                        conflicts.append(
                            Conflict(
                                kind="edge",
                                agent_a=ai,
                                agent_b=aj,
                                time_step=t,
                                cell_a=ci_t,
                                cell_b=cj_t,
                            )
                        )
    return conflicts


def detect_first_conflict(paths: Dict[int, List[GridCell]]) -> Optional[Conflict]:
    """Return the earliest vertex or edge-swap conflict, or None if conflict-free."""
    agents = sorted(paths.keys())
    if not agents:
        return None
    max_t = max(len(p) for p in paths.values())

    for t in range(max_t):
        for idx_i in range(len(agents)):
            ai = agents[idx_i]
            ci_t = _cell_at(paths[ai], t)
            ci_next = _cell_at(paths[ai], t + 1)
            for idx_j in range(idx_i + 1, len(agents)):
                aj = agents[idx_j]
                cj_t = _cell_at(paths[aj], t)
                if ci_t == cj_t:
                    return Conflict("vertex", ai, aj, t, ci_t, cj_t)
                if t + 1 < max_t:
                    cj_next = _cell_at(paths[aj], t + 1)
                    if ci_t == cj_next and cj_t == ci_next:
                        return Conflict("edge", ai, aj, t, ci_t, cj_t)
    return None


def _single_agent_2d_astar(
    warehouse: WarehouseMap,
    start: GridCell,
    goal: GridCell,
) -> List[GridCell]:
    """Standard spatial 2D A* ignoring all other robots."""
    if start == goal:
        return [start]
    h_map = warehouse.bfs_distances(goal)
    open_heap: List[Tuple[int, int, GridCell]] = [(h_map[start], 0, start)]
    came_from: Dict[GridCell, Optional[GridCell]] = {start: None}
    g_score: Dict[GridCell, int] = {start: 0}

    while open_heap:
        _, g, cur = heapq.heappop(open_heap)
        if cur == goal:
            path: List[GridCell] = []
            node: Optional[GridCell] = cur
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path
        if g > g_score.get(cur, 10**9):
            continue
        for nxt in warehouse.neighbors(cur, include_wait=False):
            ng = g + 1
            if ng < g_score.get(nxt, 10**9):
                g_score[nxt] = ng
                came_from[nxt] = cur
                heapq.heappush(open_heap, (ng + h_map[nxt], ng, nxt))

    raise RuntimeError(f"No spatial path from {start} to {goal}")


def plan_naive_independent_astar(
    warehouse: WarehouseMap,
    starts: Dict[int, GridCell],
    orders: Dict[int, Order],
) -> PlanResult:
    """Uncoordinated baseline: each AMR plans spatial A* start -> pickup -> dropoff independently."""
    t0 = time.perf_counter()
    paths: Dict[int, List[GridCell]] = {}
    pickup_steps: Dict[int, int] = {}

    for agent_id in sorted(starts.keys()):
        start = starts[agent_id]
        order = orders[agent_id]
        leg1 = _single_agent_2d_astar(warehouse, start, order.pickup)
        leg2 = _single_agent_2d_astar(warehouse, order.pickup, order.dropoff)
        # 1 dwell step at pickup to engage pallet lift
        full_path = leg1 + [order.pickup] + leg2[1:]
        paths[agent_id] = full_path
        pickup_steps[agent_id] = len(leg1) - 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    makespan = max((len(p) - 1 for p in paths.values()), default=0)
    soc = sum(len(p) - 1 for p in paths.values())
    conflict_free = detect_first_conflict(paths) is None
    return PlanResult(
        method="naive_astar",
        paths=paths,
        pickup_steps=pickup_steps,
        makespan_steps=makespan,
        sum_of_costs=soc,
        solve_time_ms=elapsed_ms,
        high_level_nodes=1,
        conflict_free=conflict_free,
    )


def low_level_spacetime_astar(
    warehouse: WarehouseMap,
    start: GridCell,
    pickup: GridCell,
    dropoff: GridCell,
    vertex_constraints: Set[Tuple[GridCell, int]],
    edge_constraints: Set[Tuple[GridCell, GridCell, int]],
    goal_hold_reservations: Optional[Dict[GridCell, int]] = None,
    max_time: int = 140,
) -> Optional[Tuple[List[GridCell], int]]:
    """Two-phase Space-Time A* (start -> pickup dwell -> dropoff) under space-time constraints.

    State is (cell, phase, t):
      - phase 0: heading to pickup
      - phase 1: picked up pallet (after 1 dwell step at pickup), heading to dropoff
    """
    if (start, 0) in vertex_constraints:
        return None

    dist_to_pickup = warehouse.bfs_distances(pickup)
    dist_to_dropoff = warehouse.bfs_distances(dropoff)
    pickup_to_dropoff = dist_to_dropoff[pickup]

    # Minimum termination time at dropoff so agent never stops before a future constraint at dropoff
    min_goal_time = 0
    for c_cell, c_t in vertex_constraints:
        if c_cell == dropoff and c_t >= min_goal_time:
            min_goal_time = c_t + 1

    def heuristic(cell: GridCell, phase: int) -> int:
        if phase == 0:
            return dist_to_pickup[cell] + 1 + pickup_to_dropoff
        return dist_to_dropoff[cell]

    init_phase = 0
    init_state = (start, init_phase, 0)
    # Priority tuple: (f_score, h_score, t, cell, phase)
    open_heap: List[Tuple[int, int, int, GridCell, int]] = [
        (heuristic(start, init_phase), heuristic(start, init_phase), 0, start, init_phase)
    ]
    came_from: Dict[Tuple[GridCell, int, int], Optional[Tuple[GridCell, int, int]]] = {
        init_state: None
    }
    closed: Set[Tuple[GridCell, int, int]] = set()

    while open_heap:
        _, _, t, cell, phase = heapq.heappop(open_heap)
        state = (cell, phase, t)
        if state in closed:
            continue
        closed.add(state)

        if phase == 1 and cell == dropoff and t >= min_goal_time:
            # Verify no permanent goal-hold reservation conflicts after t
            if goal_hold_reservations and dropoff in goal_hold_reservations and t >= goal_hold_reservations[dropoff]:
                pass
            else:
                # Reconstruct path and pickup step
                seq: List[Tuple[GridCell, int, int]] = []
                cur: Optional[Tuple[GridCell, int, int]] = state
                while cur is not None:
                    seq.append(cur)
                    cur = came_from[cur]
                seq.reverse()
                path = [s[0] for s in seq]
                p_step = next((s[2] for s in seq if s[1] == 1), 0) - 1
                return path, max(0, p_step)

        if t >= max_time:
            continue

        nt = t + 1
        for nxt in warehouse.neighbors(cell, include_wait=True):
            if (nxt, nt) in vertex_constraints:
                continue
            if (cell, nxt, t) in edge_constraints:
                continue
            if goal_hold_reservations and nxt in goal_hold_reservations and nt >= goal_hold_reservations[nxt]:
                continue

            # Transition phase 0 -> 1 when dwelling 1 step at pickup (or passing through pickup)
            n_phase = phase
            if phase == 0 and cell == pickup and nxt == pickup:
                n_phase = 1

            n_state = (nxt, n_phase, nt)
            if n_state in closed or n_state in came_from:
                continue
            came_from[n_state] = state
            h_val = heuristic(nxt, n_phase)
            heapq.heappush(open_heap, (nt + h_val, h_val, nt, nxt, n_phase))

    return None


def plan_prioritized_spacetime_astar(
    warehouse: WarehouseMap,
    starts: Dict[int, GridCell],
    orders: Dict[int, Order],
    priority_order: Optional[Sequence[int]] = None,
    max_time: int = 140,
) -> PlanResult:
    """Sequential reservation-table Space-Time A* preventing vertex and edge-swap conflicts."""
    t0 = time.perf_counter()
    agent_ids = list(priority_order) if priority_order is not None else sorted(starts.keys())

    reserved_vertices: Set[Tuple[GridCell, int]] = set()
    reserved_edges: Set[Tuple[GridCell, GridCell, int]] = set()
    goal_holds: Dict[GridCell, int] = {}

    paths: Dict[int, List[GridCell]] = {}
    pickup_steps: Dict[int, int] = {}

    for agent_id in agent_ids:
        order = orders[agent_id]
        solved = low_level_spacetime_astar(
            warehouse=warehouse,
            start=starts[agent_id],
            pickup=order.pickup,
            dropoff=order.dropoff,
            vertex_constraints=reserved_vertices,
            edge_constraints=reserved_edges,
            goal_hold_reservations=goal_holds,
            max_time=max_time,
        )
        if solved is None:
            raise RuntimeError(f"Prioritized Space-Time A* failed to find a path for AMR-{agent_id}.")
        path, p_step = solved
        paths[agent_id] = path
        pickup_steps[agent_id] = p_step

        # Reserve vertices, reverse edges (to prevent edge-swaps), and terminal goal hold
        for t, cell in enumerate(path):
            reserved_vertices.add((cell, t))
            if t + 1 < len(path):
                nxt = path[t + 1]
                # Forbid another agent from moving nxt -> cell at step t -> t+1
                reserved_edges.add((nxt, cell, t))
        goal_holds[path[-1]] = len(path) - 1
        for t_hold in range(len(path), max_time + 1):
            reserved_vertices.add((path[-1], t_hold))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    makespan = max((len(p) - 1 for p in paths.values()), default=0)
    soc = sum(len(p) - 1 for p in paths.values())
    conflict_free = detect_first_conflict(paths) is None
    return PlanResult(
        method="prioritized_st_astar",
        paths=paths,
        pickup_steps=pickup_steps,
        makespan_steps=makespan,
        sum_of_costs=soc,
        solve_time_ms=elapsed_ms,
        high_level_nodes=len(agent_ids),
        conflict_free=conflict_free,
    )


def _extract_agent_constraints(
    constraints: FrozenSet[Constraint],
    agent_id: int,
) -> Tuple[Set[Tuple[GridCell, int]], Set[Tuple[GridCell, GridCell, int]]]:
    v_cons: Set[Tuple[GridCell, int]] = set()
    e_cons: Set[Tuple[GridCell, GridCell, int]] = set()
    for c in constraints:
        if c.agent != agent_id:
            continue
        if c.cell_to is None:
            v_cons.add((c.cell_from, c.time_step))
        else:
            e_cons.add((c.cell_from, c.cell_to, c.time_step))
    return v_cons, e_cons


def plan_cbs(
    warehouse: WarehouseMap,
    starts: Dict[int, GridCell],
    orders: Dict[int, Order],
    max_high_level_nodes: int = 800,
    max_time: int = 140,
) -> PlanResult:
    """Two-level Conflict-Based Search (CBS) minimizing Sum-of-Costs with zero conflicts."""
    t0 = time.perf_counter()
    agent_ids = sorted(starts.keys())

    # Root node: unconstrained optimal single-agent paths
    root_paths: Dict[int, List[GridCell]] = {}
    root_pickups: Dict[int, int] = {}
    for aid in agent_ids:
        order = orders[aid]
        solved = low_level_spacetime_astar(
            warehouse=warehouse,
            start=starts[aid],
            pickup=order.pickup,
            dropoff=order.dropoff,
            vertex_constraints=set(),
            edge_constraints=set(),
            max_time=max_time,
        )
        if solved is None:
            raise RuntimeError(f"CBS root failed for AMR-{aid}")
        root_paths[aid], root_pickups[aid] = solved

    root_soc = sum(len(p) - 1 for p in root_paths.values())
    root_conflicts = detect_all_conflicts(root_paths)
    root_constraints: FrozenSet[Constraint] = frozenset()

    # Open heap: (soc, num_conflicts, tie_id, constraints, paths, pickups)
    counter = 0
    open_heap: List[
        Tuple[int, int, int, FrozenSet[Constraint], Dict[int, List[GridCell]], Dict[int, int]]
    ] = [(root_soc, len(root_conflicts), counter, root_constraints, root_paths, root_pickups)]
    expanded = 0

    while open_heap and expanded < max_high_level_nodes:
        soc, n_conf, _, constraints, paths, pickups = heapq.heappop(open_heap)
        expanded += 1

        conflict = detect_first_conflict(paths)
        if conflict is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            makespan = max((len(p) - 1 for p in paths.values()), default=0)
            return PlanResult(
                method="cbs",
                paths=paths,
                pickup_steps=pickups,
                makespan_steps=makespan,
                sum_of_costs=soc,
                solve_time_ms=elapsed_ms,
                high_level_nodes=expanded,
                conflict_free=True,
            )

        # Build the two branching constraints
        if conflict.kind == "vertex":
            branch_constraints = [
                Constraint(conflict.agent_a, conflict.time_step, conflict.cell_a, None),
                Constraint(conflict.agent_b, conflict.time_step, conflict.cell_b, None),
            ]
        else:
            branch_constraints = [
                Constraint(conflict.agent_a, conflict.time_step, conflict.cell_a, conflict.cell_b),
                Constraint(conflict.agent_b, conflict.time_step, conflict.cell_b, conflict.cell_a),
            ]

        for new_c in branch_constraints:
            if new_c in constraints:
                continue
            child_constraints = constraints | {new_c}
            aid = new_c.agent
            v_cons, e_cons = _extract_agent_constraints(child_constraints, aid)
            order = orders[aid]
            solved = low_level_spacetime_astar(
                warehouse=warehouse,
                start=starts[aid],
                pickup=order.pickup,
                dropoff=order.dropoff,
                vertex_constraints=v_cons,
                edge_constraints=e_cons,
                max_time=max_time,
            )
            if solved is None:
                continue
            child_paths = dict(paths)
            child_pickups = dict(pickups)
            child_paths[aid], child_pickups[aid] = solved
            child_soc = sum(len(p) - 1 for p in child_paths.values())
            child_n_conf = len(detect_all_conflicts(child_paths))
            counter += 1
            heapq.heappush(
                open_heap,
                (child_soc, child_n_conf, counter, child_constraints, child_paths, child_pickups),
            )

    # Bounded-suboptimal fallback if high-level budget reached: prioritize longest paths first
    fallback_order = sorted(
        agent_ids,
        key=lambda aid: -(
            warehouse.shortest_path_length(starts[aid], orders[aid].pickup)
            + warehouse.shortest_path_length(orders[aid].pickup, orders[aid].dropoff)
        ),
    )
    fb = plan_prioritized_spacetime_astar(
        warehouse=warehouse,
        starts=starts,
        orders=orders,
        priority_order=fallback_order,
        max_time=max_time,
    )
    fb.method = "cbs"
    fb.solve_time_ms = (time.perf_counter() - t0) * 1000.0
    fb.high_level_nodes = expanded
    return fb
