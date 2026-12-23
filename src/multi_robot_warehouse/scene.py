"""240 Hz PyBullet 3D multi-AMR warehouse simulator with real contact physics and safety shield."""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p

from .allocator import AssignmentResult, assign_greedy, assign_hungarian
from .amr_urdf import AMR_RADIUS, PALLET_SIZE, generate_amr_urdf
from .planner import (
    PlanResult,
    detect_all_conflicts,
    plan_cbs,
    plan_naive_independent_astar,
    plan_prioritized_spacetime_astar,
)
from .warehouse import AMR_PALETTE, GridCell, OrderWave, WarehouseMap

PHYSICS_HZ = 240
PHYSICS_DT = 1.0 / PHYSICS_HZ
STEP_DURATION = 0.80  # seconds per discrete grid step (nominal 1.25 m/s)
TELEMETRY_STRIDE = 12  # 20 Hz telemetry sampling (240 / 12)


@dataclass
class FleetSimulationResult:
    """Complete 240 Hz PyBullet benchmark output for one coordination method."""

    method: str
    label: str
    orders_total: int
    orders_completed: int
    makespan_s: float
    throughput_orders_per_min: float
    total_fleet_distance_m: float
    per_robot_distance_m: Dict[int, float]
    robot_robot_collisions: int
    deadlock_events: int
    min_clearance_cm: float
    planner_solve_time_ms: float
    high_level_nodes: int
    planned_conflicts: int
    collision_locations: List[Tuple[float, float]] = field(default_factory=list)
    deadlock_locations: List[Tuple[float, float]] = field(default_factory=list)
    time_series_s: List[float] = field(default_factory=list)
    min_clearance_series_cm: List[float] = field(default_factory=list)
    cumulative_orders_series: List[int] = field(default_factory=list)
    trajectories: Dict[int, List[Tuple[float, float]]] = field(default_factory=dict)


def _minimum_jerk_alpha(u: float) -> Tuple[float, float]:
    """Return quintic minimum-jerk interpolation position s(u) and derivative ds/du on [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    u2 = u * u
    u3 = u2 * u
    s = 10.0 * u3 - 15.0 * u3 * u + 6.0 * u3 * u2
    ds = 30.0 * u2 - 60.0 * u3 + 30.0 * u3 * u
    return s, ds


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class WarehousePyBulletScene:
    """3D PyBullet warehouse world with shelving racks, floor markings, 8 AMRs, and pallets."""

    def __init__(self, warehouse: WarehouseMap, num_robots: int = 8) -> None:
        self.warehouse = warehouse
        self.num_robots = num_robots
        self.client_id = p.connect(p.DIRECT)
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="amr_urdf_")
        self.robot_ids: Dict[int, int] = {}
        self.pallet_ids: Dict[int, int] = {}
        self.rack_ids: List[int] = []
        self._build_world()

    def close(self) -> None:
        if p.isConnected(self.client_id):
            p.disconnect(self.client_id)
        self._tmp_dir.cleanup()

    def _add_box(
        self,
        half_extents: Tuple[float, float, float],
        position: Tuple[float, float, float],
        rgba: Tuple[float, float, float, float],
        with_collision: bool = True,
    ) -> int:
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=rgba,
            physicsClientId=self.client_id,
        )
        col = (
            p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=half_extents,
                physicsClientId=self.client_id,
            )
            if with_collision
            else -1
        )
        return p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=position,
            physicsClientId=self.client_id,
        )

    def _build_world(self) -> None:
        cid = self.client_id
        p.resetSimulation(physicsClientId=cid)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        p.setTimeStep(PHYSICS_DT, physicsClientId=cid)
        p.setPhysicsEngineParameter(
            fixedTimeStep=PHYSICS_DT,
            numSolverIterations=30,
            physicsClientId=cid,
        )

        w_m = self.warehouse.width * self.warehouse.cell_size
        h_m = self.warehouse.height * self.warehouse.cell_size

        # Concrete warehouse floor slab
        self._add_box(
            half_extents=(w_m * 0.5 + 1.0, h_m * 0.5 + 1.0, 0.05),
            position=(w_m * 0.5, h_m * 0.5, -0.05),
            rgba=(0.85, 0.87, 0.90, 1.0),
            with_collision=True,
        )

        # Subtle dark aisle grid strips on floor (visual only)
        for gx in range(self.warehouse.width + 1):
            self._add_box(
                half_extents=(0.012, h_m * 0.5, 0.0015),
                position=(gx * self.warehouse.cell_size, h_m * 0.5, 0.001),
                rgba=(0.74, 0.77, 0.81, 1.0),
                with_collision=False,
            )
        for gy in range(self.warehouse.height + 1):
            self._add_box(
                half_extents=(w_m * 0.5, 0.012, 0.0015),
                position=(w_m * 0.5, gy * self.warehouse.cell_size, 0.001),
                rgba=(0.74, 0.77, 0.81, 1.0),
                with_collision=False,
            )

        # West pickup zone strip (amber) & East packing zone strip (emerald)
        for y in (1, 3, 5, 7, 9):
            cx, cy, _ = self.warehouse.cell_to_world((0, y))
            self._add_box(
                half_extents=(0.40, 0.40, 0.003),
                position=(cx, cy, 0.003),
                rgba=(0.98, 0.80, 0.22, 0.9),
                with_collision=False,
            )
            cx2, cy2, _ = self.warehouse.cell_to_world((14, y))
            self._add_box(
                half_extents=(0.40, 0.40, 0.003),
                position=(cx2, cy2, 0.003),
                rgba=(0.24, 0.78, 0.48, 0.9),
                with_collision=False,
            )

        # Low industrial perimeter walls
        wall_h = 0.45
        wall_rgba = (0.30, 0.35, 0.42, 1.0)
        self._add_box((w_m * 0.5 + 0.15, 0.08, wall_h * 0.5), (w_m * 0.5, -0.08, wall_h * 0.5), wall_rgba)
        self._add_box((w_m * 0.5 + 0.15, 0.08, wall_h * 0.5), (w_m * 0.5, h_m + 0.08, wall_h * 0.5), wall_rgba)
        self._add_box((0.08, h_m * 0.5 + 0.15, wall_h * 0.5), (-0.08, h_m * 0.5, wall_h * 0.5), wall_rgba)
        self._add_box((0.08, h_m * 0.5 + 0.15, wall_h * 0.5), (w_m + 0.08, h_m * 0.5, wall_h * 0.5), wall_rgba)

        # 12 Industrial 3D Shelving Racks (collision footprint + visual posts, beams, & cargo totes)
        rng = np.random.default_rng(101)
        tote_colors = [
            (0.76, 0.58, 0.36, 1.0),
            (0.68, 0.50, 0.30, 1.0),
            (0.24, 0.46, 0.72, 1.0),
            (0.28, 0.58, 0.44, 1.0),
        ]
        for x0, y0, x1, y1 in self.warehouse.rack_blocks:
            rx = 0.5 * (x0 + x1 + 1) * self.warehouse.cell_size
            ry = 0.5 * (y0 + y1 + 1) * self.warehouse.cell_size
            hx = 0.5 * (x1 - x0 + 1) * self.warehouse.cell_size - 0.06
            hy = 0.5 * (y1 - y0 + 1) * self.warehouse.cell_size - 0.06

            rack_body = self._add_box(
                half_extents=(hx, hy, 0.18),
                position=(rx, ry, 0.18),
                rgba=(0.24, 0.28, 0.34, 1.0),
                with_collision=True,
            )
            self.rack_ids.append(rack_body)

            rack_h = 1.45
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    self._add_box(
                        half_extents=(0.04, 0.04, rack_h * 0.5),
                        position=(rx + sx * (hx - 0.05), ry + sy * (hy - 0.05), rack_h * 0.5),
                        rgba=(0.18, 0.24, 0.32, 1.0),
                        with_collision=False,
                    )

            for level_z in (0.42, 0.88, 1.32):
                self._add_box(
                    half_extents=(hx, hy, 0.025),
                    position=(rx, ry, level_z),
                    rgba=(0.90, 0.45, 0.12, 1.0),
                    with_collision=False,
                )
                for cx in range(x0, x1 + 1):
                    for cy in range(y0, y1 + 1):
                        bx, by, _ = self.warehouse.cell_to_world((cx, cy))
                        c_rgba = tote_colors[int(rng.integers(0, len(tote_colors)))]
                        bh = float(rng.uniform(0.14, 0.19))
                        self._add_box(
                            half_extents=(0.30, 0.30, bh),
                            position=(bx, by, level_z + 0.025 + bh),
                            rgba=c_rgba,
                            with_collision=False,
                        )

        urdf_dir = Path(self._tmp_dir.name)
        for i in range(self.num_robots):
            rgb = AMR_PALETTE[i % len(AMR_PALETTE)]
            urdf_path = generate_amr_urdf(i, rgb, urdf_dir)
            sx, sy, _ = self.warehouse.cell_to_world(self.warehouse.start_cells[i])
            body_id = p.loadURDF(
                str(urdf_path),
                basePosition=[sx, sy, 0.005],
                baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
                physicsClientId=cid,
            )
            p.changeDynamics(
                body_id,
                -1,
                lateralFriction=0.05,
                linearDamping=0.0,
                angularDamping=0.0,
                restitution=0.05,
                physicsClientId=cid,
            )
            self.robot_ids[i] = body_id

            px, py, pz = PALLET_SIZE
            pal_vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=(px * 0.5, py * 0.5, pz * 0.5),
                rgbaColor=(0.86, 0.68, 0.38, 1.0),
                physicsClientId=cid,
            )
            pal_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=pal_vis,
                basePosition=[sx, sy, -5.0],
                physicsClientId=cid,
            )
            self.pallet_ids[i] = pal_id

    def reset_robots(self, start_cells: Dict[int, GridCell]) -> None:
        cid = self.client_id
        for i, cell in start_cells.items():
            x, y, _ = self.warehouse.cell_to_world(cell)
            p.resetBasePositionAndOrientation(
                self.robot_ids[i],
                [x, y, 0.005],
                p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
                physicsClientId=cid,
            )
            p.resetBaseVelocity(self.robot_ids[i], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=cid)
            p.resetBasePositionAndOrientation(
                self.pallet_ids[i],
                [x, y, -5.0],
                [0.0, 0.0, 0.0, 1.0],
                physicsClientId=cid,
            )

    def render_isometric_camera(self, width: int = 640, height: int = 620) -> np.ndarray:
        """Render a crisp 3D isometric warehouse camera frame as RGB uint8 (H, W, 3)."""
        cid = self.client_id
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[7.5, 5.5, 0.45],
            distance=14.6,
            yaw=34.0,
            pitch=-46.0,
            roll=0.0,
            upAxisIndex=2,
            physicsClientId=cid,
        )
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=48.0,
            aspect=float(width) / float(height),
            nearVal=0.2,
            farVal=50.0,
            physicsClientId=cid,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_TINY_RENDERER,
            lightDirection=[0.6, -0.4, 1.2],
            lightColor=[1.0, 0.99, 0.96],
            lightAmbientCoeff=0.62,
            lightDiffuseCoeff=0.72,
            lightSpecularCoeff=0.18,
            shadow=0,
            physicsClientId=cid,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape((height, width, 4))[:, :, :3]
        return rgb


def run_fleet_simulation(
    warehouse: WarehouseMap,
    waves: Sequence[OrderWave],
    method: str,
    frame_callback: Optional[
        Callable[[float, int, Dict[int, Tuple[float, float, float]], Dict[int, bool], Dict[int, List[GridCell]], float, int, np.ndarray], None]
    ] = None,
    frame_stride_telemetry: int = 1,
) -> FleetSimulationResult:
    """Run a full 240 Hz PyBullet multi-wave fleet benchmark for one coordination method."""
    method_labels = {
        "naive_astar": "Naive Independent A* + Greedy",
        "prioritized_st_astar": "Prioritized Space-Time A* + Hungarian",
        "cbs_hungarian": "CBS + Hungarian + Safety Shield",
    }
    if method not in method_labels:
        raise ValueError(f"Unknown method: {method}")

    num_robots = len(warehouse.start_cells)
    use_safety_shield = method == "cbs_hungarian"
    scene = WarehousePyBulletScene(warehouse, num_robots=num_robots)
    cid = scene.client_id

    try:
        current_cells: Dict[int, GridCell] = {i: warehouse.start_cells[i] for i in range(num_robots)}
        scene.reset_robots(current_cells)

        orders_total = sum(len(w.orders) for w in waves)
        orders_completed = 0
        total_solve_ms = 0.0
        total_hl_nodes = 0
        total_planned_conflicts = 0
        robot_robot_collisions = 0
        deadlock_events = 0
        min_clearance_m = float("inf")

        per_robot_dist: Dict[int, float] = {i: 0.0 for i in range(num_robots)}
        trajectories: Dict[int, List[Tuple[float, float]]] = {i: [] for i in range(num_robots)}
        collision_locations: List[Tuple[float, float]] = []
        deadlock_locations: List[Tuple[float, float]] = []
        time_series_s: List[float] = []
        min_clearance_series_cm: List[float] = []
        cumulative_orders_series: List[int] = []

        sim_time = 0.0
        telemetry_idx = 0

        for wave in waves:
            pos_list = [current_cells[i] for i in range(num_robots)]
            if method == "naive_astar":
                alloc: AssignmentResult = assign_greedy(warehouse, pos_list, wave.orders)
                plan: PlanResult = plan_naive_independent_astar(warehouse, current_cells, alloc.robot_to_order)
            elif method == "prioritized_st_astar":
                alloc = assign_hungarian(warehouse, pos_list, wave.orders)
                plan = plan_prioritized_spacetime_astar(warehouse, current_cells, alloc.robot_to_order)
            else:
                alloc = assign_hungarian(warehouse, pos_list, wave.orders)
                plan = plan_cbs(warehouse, current_cells, alloc.robot_to_order)

            total_solve_ms += plan.solve_time_ms
            total_hl_nodes += plan.high_level_nodes
            if not plan.conflict_free:
                total_planned_conflicts += len(detect_all_conflicts(plan.paths))

            wave_ticks = int(math.ceil((plan.makespan_steps + 1.0) * STEP_DURATION * PHYSICS_HZ))
            prev_xy: Dict[int, np.ndarray] = {}
            for i in range(num_robots):
                pos, _ = p.getBasePositionAndOrientation(scene.robot_ids[i], physicsClientId=cid)
                prev_xy[i] = np.array([pos[0], pos[1]], dtype=np.float64)

            pair_collision_cooldown: Dict[Tuple[int, int], float] = {}
            stall_timer: Dict[int, float] = {i: 0.0 for i in range(num_robots)}
            deadlocked: Dict[int, bool] = {i: False for i in range(num_robots)}
            delivered: Dict[int, bool] = {i: False for i in range(num_robots)}
            loaded: Dict[int, bool] = {i: False for i in range(num_robots)}

            for tick in range(wave_ticks):
                wave_time = tick * PHYSICS_DT
                step_float = wave_time / STEP_DURATION
                step_idx = int(step_float)
                u = step_float - step_idx

                cur_pos: Dict[int, np.ndarray] = {}
                cur_yaw: Dict[int, float] = {}
                cur_vel: Dict[int, np.ndarray] = {}
                for i in range(num_robots):
                    pos, orn = p.getBasePositionAndOrientation(scene.robot_ids[i], physicsClientId=cid)
                    lin_v, _ = p.getBaseVelocity(scene.robot_ids[i], physicsClientId=cid)
                    cur_pos[i] = np.array([pos[0], pos[1]], dtype=np.float64)
                    cur_yaw[i] = p.getEulerFromQuaternion(orn)[2]
                    cur_vel[i] = np.array([lin_v[0], lin_v[1]], dtype=np.float64)

                cmd_vel: Dict[int, np.ndarray] = {}
                cmd_yaw_rate: Dict[int, float] = {}
                s_val, ds_du = _minimum_jerk_alpha(u)

                for i in range(num_robots):
                    path = plan.paths[i]
                    goal_xy = np.array(warehouse.cell_to_world(path[-1])[:2], dtype=np.float64)
                    pick_xy = np.array(warehouse.cell_to_world(alloc.robot_to_order[i].pickup)[:2], dtype=np.float64)

                    if deadlocked[i]:
                        cmd_vel[i] = np.zeros(2, dtype=np.float64)
                        cmd_yaw_rate[i] = 0.0
                        continue

                    if not loaded[i] and np.linalg.norm(cur_pos[i] - pick_xy) < 0.22 and step_idx >= plan.pickup_steps[i]:
                        loaded[i] = True

                    if not delivered[i] and loaded[i] and np.linalg.norm(cur_pos[i] - goal_xy) < 0.18 and step_idx >= len(path) - 2:
                        delivered[i] = True
                        loaded[i] = False
                        orders_completed += 1

                    if step_idx + 1 < len(path):
                        p0 = np.array(warehouse.cell_to_world(path[step_idx])[:2], dtype=np.float64)
                        p1 = np.array(warehouse.cell_to_world(path[step_idx + 1])[:2], dtype=np.float64)
                        target_xy = p0 + s_val * (p1 - p0)
                        ff_vel = (ds_du / STEP_DURATION) * (p1 - p0)
                    else:
                        target_xy = goal_xy
                        ff_vel = np.zeros(2, dtype=np.float64)

                    err = target_xy - cur_pos[i]
                    des_v = ff_vel + 4.8 * err

                    speed = float(np.linalg.norm(des_v))
                    max_spd = 1.65
                    if speed > max_spd:
                        des_v = des_v * (max_spd / speed)

                    cmd_vel[i] = des_v
                    if speed > 0.10:
                        des_yaw = math.atan2(des_v[1], des_v[0])
                        yaw_err = _wrap_angle(des_yaw - cur_yaw[i])
                        cmd_yaw_rate[i] = float(np.clip(5.0 * yaw_err, -4.5, 4.5))
                    else:
                        cmd_yaw_rate[i] = 0.0

                if use_safety_shield:
                    d_safe = 0.72
                    for i in range(num_robots):
                        for j in range(i + 1, num_robots):
                            diff = cur_pos[i] - cur_pos[j]
                            dist = float(np.linalg.norm(diff))
                            if 1e-4 < dist < d_safe:
                                n_hat = diff / dist
                                push = 2.6 * (d_safe - dist) * n_hat
                                cmd_vel[i] = cmd_vel[i] + push
                                cmd_vel[j] = cmd_vel[j] - push

                for i in range(num_robots):
                    p.resetBaseVelocity(
                        scene.robot_ids[i],
                        linearVelocity=[float(cmd_vel[i][0]), float(cmd_vel[i][1]), 0.0],
                        angularVelocity=[0.0, 0.0, float(cmd_yaw_rate[i])],
                        physicsClientId=cid,
                    )

                p.stepSimulation(physicsClientId=cid)
                sim_time += PHYSICS_DT

                for i in range(num_robots):
                    pos, orn = p.getBasePositionAndOrientation(scene.robot_ids[i], physicsClientId=cid)
                    xy = np.array([pos[0], pos[1]], dtype=np.float64)
                    if abs(pos[2] - 0.005) > 0.004:
                        yaw = p.getEulerFromQuaternion(orn)[2]
                        p.resetBasePositionAndOrientation(
                            scene.robot_ids[i],
                            [pos[0], pos[1], 0.005],
                            p.getQuaternionFromEuler([0.0, 0.0, yaw]),
                            physicsClientId=cid,
                        )
                    per_robot_dist[i] += float(np.linalg.norm(xy - prev_xy[i]))
                    prev_xy[i] = xy

                    pal_z = 0.275 if loaded[i] else -5.0
                    p.resetBasePositionAndOrientation(
                        scene.pallet_ids[i],
                        [pos[0], pos[1], pal_z],
                        orn,
                        physicsClientId=cid,
                    )

                for i in range(num_robots):
                    for j in range(i + 1, num_robots):
                        contacts = p.getContactPoints(
                            bodyA=scene.robot_ids[i],
                            bodyB=scene.robot_ids[j],
                            physicsClientId=cid,
                        )
                        if contacts:
                            last_t = pair_collision_cooldown.get((i, j), -10.0)
                            if sim_time - last_t > 1.2:
                                pair_collision_cooldown[(i, j)] = sim_time
                                robot_robot_collisions += 1
                                mid = 0.5 * (prev_xy[i] + prev_xy[j])
                                collision_locations.append((float(mid[0]), float(mid[1])))

                if method == "naive_astar":
                    for i in range(num_robots):
                        if delivered[i] or deadlocked[i]:
                            continue
                        path = plan.paths[i]
                        tgt_idx = min(step_idx + 1, len(path) - 1)
                        tgt_xy = np.array(warehouse.cell_to_world(path[tgt_idx])[:2], dtype=np.float64)
                        lag = float(np.linalg.norm(prev_xy[i] - tgt_xy))
                        spd = float(np.linalg.norm(cur_vel[i]))
                        near_other = any(
                            np.linalg.norm(prev_xy[i] - prev_xy[j]) < 0.72
                            for j in range(num_robots)
                            if j != i
                        )
                        if lag > 0.35 and spd < 0.14 and near_other:
                            stall_timer[i] += PHYSICS_DT
                            if stall_timer[i] >= 1.5:
                                deadlocked[i] = True
                                deadlock_events += 1
                                deadlock_locations.append((float(prev_xy[i][0]), float(prev_xy[i][1])))
                        else:
                            stall_timer[i] = max(0.0, stall_timer[i] - 0.5 * PHYSICS_DT)

                wave_done = all(delivered[i] or deadlocked[i] for i in range(num_robots))
                if tick % TELEMETRY_STRIDE == 0 or wave_done:
                    step_min_clear = float("inf")
                    for i in range(num_robots):
                        trajectories[i].append((float(prev_xy[i][0]), float(prev_xy[i][1])))
                        for j in range(i + 1, num_robots):
                            c_dist = float(np.linalg.norm(prev_xy[i] - prev_xy[j])) - 2.0 * AMR_RADIUS
                            if c_dist < step_min_clear:
                                step_min_clear = c_dist
                    step_min_clear = max(0.0, step_min_clear)
                    if step_min_clear < min_clearance_m:
                        min_clearance_m = step_min_clear

                    time_series_s.append(float(sim_time))
                    min_clearance_series_cm.append(float(step_min_clear * 100.0))
                    cumulative_orders_series.append(int(orders_completed))

                    if frame_callback is not None and (wave_done or telemetry_idx % frame_stride_telemetry == 0):
                        poses_snap: Dict[int, Tuple[float, float, float]] = {}
                        for i in range(num_robots):
                            pos, orn = p.getBasePositionAndOrientation(scene.robot_ids[i], physicsClientId=cid)
                            poses_snap[i] = (float(pos[0]), float(pos[1]), float(p.getEulerFromQuaternion(orn)[2]))
                        rgb_3d = scene.render_isometric_camera(width=640, height=620)
                        frame_callback(
                            sim_time,
                            wave.wave_id,
                            poses_snap,
                            dict(loaded),
                            plan.paths,
                            step_min_clear * 100.0,
                            orders_completed,
                            rgb_3d,
                        )
                    telemetry_idx += 1

                if wave_done:
                    break

            used_next = set()
            next_cells: Dict[int, GridCell] = {}
            for i in range(num_robots):
                if delivered[i]:
                    cell = plan.paths[i][-1]
                else:
                    cell = warehouse.world_to_cell(float(prev_xy[i][0]), float(prev_xy[i][1]))
                    if not warehouse.is_free(cell) or cell in used_next:
                        free_sorted = sorted(
                            warehouse.free_cells(),
                            key=lambda c: (c[0] - prev_xy[i][0]) ** 2 + (c[1] - prev_xy[i][1]) ** 2,
                        )
                        cell = next(c for c in free_sorted if c not in used_next)
                used_next.add(cell)
                next_cells[i] = cell
            current_cells = next_cells
            if method == "naive_astar":
                scene.reset_robots(current_cells)

        makespan_s = float(sim_time)
        throughput = (orders_completed / makespan_s * 60.0) if makespan_s > 0 else 0.0
        total_dist = float(sum(per_robot_dist.values()))

        return FleetSimulationResult(
            method=method,
            label=method_labels[method],
            orders_total=orders_total,
            orders_completed=orders_completed,
            makespan_s=makespan_s,
            throughput_orders_per_min=throughput,
            total_fleet_distance_m=total_dist,
            per_robot_distance_m={k: round(v, 3) for k, v in per_robot_dist.items()},
            robot_robot_collisions=robot_robot_collisions,
            deadlock_events=deadlock_events,
            min_clearance_cm=float(min_clearance_m * 100.0) if math.isfinite(min_clearance_m) else 0.0,
            planner_solve_time_ms=float(total_solve_ms),
            high_level_nodes=int(total_hl_nodes),
            planned_conflicts=int(total_planned_conflicts),
            collision_locations=collision_locations,
            deadlock_locations=deadlock_locations,
            time_series_s=time_series_s,
            min_clearance_series_cm=min_clearance_series_cm,
            cumulative_orders_series=cumulative_orders_series,
            trajectories=trajectories,
        )
    finally:
        scene.close()
