"""Multi-Robot Warehouse Fleet & Deadlock-Free Coordination Suite."""

from .warehouse import WarehouseMap, Order, OrderWave, build_default_warehouse, generate_order_waves
from .allocator import AssignmentResult, assign_greedy, assign_hungarian
from .planner import (
    Conflict,
    Constraint,
    PlanResult,
    detect_first_conflict,
    plan_cbs,
    plan_naive_independent_astar,
    plan_prioritized_spacetime_astar,
)

__all__ = [
    "WarehouseMap",
    "Order",
    "OrderWave",
    "build_default_warehouse",
    "generate_order_waves",
    "AssignmentResult",
    "assign_greedy",
    "assign_hungarian",
    "Conflict",
    "Constraint",
    "PlanResult",
    "detect_first_conflict",
    "plan_naive_independent_astar",
    "plan_prioritized_spacetime_astar",
    "plan_cbs",
]
