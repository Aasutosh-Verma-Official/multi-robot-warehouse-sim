"""Deterministic test suite for the Multi-Robot Warehouse Fleet & Coordination Suite."""

from __future__ import annotations

from multi_robot_warehouse import (
    Order,
    WarehouseMap,
    assign_greedy,
    assign_hungarian,
    build_default_warehouse,
    detect_first_conflict,
    generate_order_waves,
    plan_cbs,
    plan_naive_independent_astar,
    plan_prioritized_spacetime_astar,
)
from multi_robot_warehouse.planner import detect_all_conflicts, low_level_spacetime_astar
from multi_robot_warehouse.scene import run_fleet_simulation


def test_warehouse_connectivity_and_layout() -> None:
    wh = build_default_warehouse()
    assert wh.width == 15
    assert wh.height == 11
    assert len(wh.rack_blocks) == 12
    assert len(wh.start_cells) == 8
    assert wh.is_fully_connected()
    for cell in wh.start_cells:
        assert wh.is_free(cell)


def test_order_waves_deterministic_and_distinct() -> None:
    wh = build_default_warehouse()
    waves_a = generate_order_waves(wh, num_robots=8, num_waves=3, seed=42)
    waves_b = generate_order_waves(wh, num_robots=8, num_waves=3, seed=42)
    assert waves_a == waves_b
    assert len(waves_a) == 3
    assert sum(len(w.orders) for w in waves_a) == 24
    for w in waves_a:
        dropoffs = [o.dropoff for o in w.orders]
        assert len(set(dropoffs)) == len(dropoffs)


def test_hungarian_optimality_vs_greedy() -> None:
    wh = build_default_warehouse()
    waves = generate_order_waves(wh, num_robots=8, num_waves=3, seed=42)

    g_pos = list(wh.start_cells)
    h_pos = list(wh.start_cells)
    g_total = 0
    h_total = 0
    for w in waves:
        ar_g = assign_greedy(wh, g_pos, w.orders)
        ar_h = assign_hungarian(wh, h_pos, w.orders)
        # On identical robot positions, Hungarian must never exceed Greedy
        ar_h_same = assign_hungarian(wh, g_pos, w.orders)
        assert ar_h_same.total_fleet_distance <= ar_g.total_fleet_distance
        g_total += ar_g.total_fleet_distance
        h_total += ar_h.total_fleet_distance
        g_pos = [ar_g.robot_to_order[i].dropoff for i in range(8)]
        h_pos = [ar_h.robot_to_order[i].dropoff for i in range(8)]

    assert h_total < g_total


def test_vertex_conflict_detection() -> None:
    paths = {
        0: [(0, 0), (1, 0), (2, 0)],
        1: [(1, 1), (1, 0), (1, 2)],
    }
    conflict = detect_first_conflict(paths)
    assert conflict is not None
    assert conflict.kind == "vertex"
    assert conflict.time_step == 1
    assert conflict.cell_a == (1, 0)


def test_edge_swap_conflict_detection() -> None:
    paths = {
        0: [(0, 0), (1, 0), (2, 0)],
        1: [(2, 0), (1, 0), (0, 0)],
    }
    # Step 1 is a vertex conflict at (1, 0); test pure adjacent swap:
    swap_paths = {
        0: [(1, 0), (2, 0)],
        1: [(2, 0), (1, 0)],
    }
    conflict = detect_first_conflict(swap_paths)
    assert conflict is not None
    assert conflict.kind == "edge"
    assert conflict.time_step == 0
    assert conflict.cell_a == (1, 0)
    assert conflict.cell_b == (2, 0)
    assert detect_first_conflict(paths) is not None


def test_low_level_spacetime_astar_respects_constraints() -> None:
    wh = build_default_warehouse()
    # Force robot away from (1, 2) at t=1
    solved = low_level_spacetime_astar(
        warehouse=wh,
        start=(1, 1),
        pickup=(1, 3),
        dropoff=(1, 5),
        vertex_constraints={((1, 2), 1)},
        edge_constraints=set(),
    )
    assert solved is not None
    path, pickup_step = solved
    assert path[0] == (1, 1)
    assert path[-1] == (1, 5)
    assert path[1] != (1, 2)
    assert path[pickup_step] == (1, 3)


def test_cbs_resolves_tight_head_on_corridor_swap() -> None:
    # 5x2 corridor with a single passing alcove at (2, 1)
    obstacles = {(0, 1), (1, 1), (3, 1), (4, 1)}
    corridor = WarehouseMap(
        width=5,
        height=2,
        cell_size=1.0,
        obstacles=obstacles,
        pickup_bays=[(0, 0), (4, 0)],
        dropoff_stations=[(4, 0), (0, 0)],
        start_cells=[(0, 0), (4, 0)],
        rack_blocks=[],
    )
    starts = {0: (0, 0), 1: (4, 0)}
    orders = {
        0: Order(order_id=0, wave_id=0, pickup=(1, 0), dropoff=(4, 0)),
        1: Order(order_id=1, wave_id=0, pickup=(3, 0), dropoff=(0, 0)),
    }
    naive = plan_naive_independent_astar(corridor, starts, orders)
    assert not naive.conflict_free

    cbs = plan_cbs(corridor, starts, orders)
    assert cbs.conflict_free
    assert detect_first_conflict(cbs.paths) is None
    assert cbs.paths[0][-1] == (4, 0)
    assert cbs.paths[1][-1] == (0, 0)


def test_prioritized_spacetime_astar_conflict_free_on_wave_zero() -> None:
    wh = build_default_warehouse()
    waves = generate_order_waves(wh, num_robots=8, num_waves=3, seed=42)
    starts = {i: wh.start_cells[i] for i in range(8)}
    ar = assign_hungarian(wh, list(wh.start_cells), waves[0].orders)
    pr = plan_prioritized_spacetime_astar(wh, starts, ar.robot_to_order)
    assert pr.conflict_free
    assert len(detect_all_conflicts(pr.paths)) == 0


def test_cbs_matches_or_beats_prioritized_sum_of_costs() -> None:
    wh = build_default_warehouse()
    waves = generate_order_waves(wh, num_robots=8, num_waves=3, seed=42)
    starts = {i: wh.start_cells[i] for i in range(8)}
    ar = assign_hungarian(wh, list(wh.start_cells), waves[0].orders)

    prio = plan_prioritized_spacetime_astar(wh, starts, ar.robot_to_order)
    cbs = plan_cbs(wh, starts, ar.robot_to_order)

    assert cbs.conflict_free
    assert cbs.sum_of_costs <= prio.sum_of_costs


def test_pybullet_240hz_zero_collision_cbs_vs_naive() -> None:
    wh = build_default_warehouse()
    waves = generate_order_waves(wh, num_robots=8, num_waves=1, seed=42)

    cbs_res = run_fleet_simulation(wh, waves, method="cbs_hungarian")
    assert cbs_res.orders_completed == 8
    assert cbs_res.robot_robot_collisions == 0
    assert cbs_res.deadlock_events == 0
    assert cbs_res.min_clearance_cm > 10.0

    naive_res = run_fleet_simulation(wh, waves, method="naive_astar")
    assert naive_res.robot_robot_collisions > 0
