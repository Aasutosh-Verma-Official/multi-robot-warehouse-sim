"""Structured 15x11 warehouse grid, shortest-path queries, and deterministic multi-wave orders."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

GridCell = Tuple[int, int]

# Distinct high-contrast RGB colors (0..1) for 8 AMRs
AMR_PALETTE: Tuple[Tuple[float, float, float], ...] = (
    (0.15, 0.52, 0.96),  # AMR-0: Royal Blue
    (0.10, 0.74, 0.48),  # AMR-1: Emerald
    (0.96, 0.48, 0.14),  # AMR-2: Tangerine
    (0.62, 0.34, 0.92),  # AMR-3: Violet
    (0.06, 0.72, 0.84),  # AMR-4: Cyan
    (0.94, 0.76, 0.10),  # AMR-5: Amber
    (0.90, 0.24, 0.48),  # AMR-6: Rose
    (0.36, 0.76, 0.20),  # AMR-7: Lime
)


@dataclass(frozen=True)
class Order:
    """Single warehouse pickup-to-dropoff delivery task."""

    order_id: int
    wave_id: int
    pickup: GridCell
    dropoff: GridCell


@dataclass(frozen=True)
class OrderWave:
    """Batch of concurrent orders dispatched to the fleet."""

    wave_id: int
    orders: Tuple[Order, ...]


class WarehouseMap:
    """2D discrete warehouse grid backed by 1.0 m cells for 3D PyBullet grounding."""

    def __init__(
        self,
        width: int,
        height: int,
        cell_size: float,
        obstacles: Set[GridCell],
        pickup_bays: Sequence[GridCell],
        dropoff_stations: Sequence[GridCell],
        start_cells: Sequence[GridCell],
        rack_blocks: Sequence[Tuple[int, int, int, int]],
    ) -> None:
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.obstacles: Set[GridCell] = set(obstacles)
        self.pickup_bays: Tuple[GridCell, ...] = tuple(pickup_bays)
        self.dropoff_stations: Tuple[GridCell, ...] = tuple(dropoff_stations)
        self.start_cells: Tuple[GridCell, ...] = tuple(start_cells)
        self.rack_blocks: Tuple[Tuple[int, int, int, int], ...] = tuple(rack_blocks)
        self._dist_cache: Dict[GridCell, Dict[GridCell, int]] = {}

    def in_bounds(self, cell: GridCell) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def is_free(self, cell: GridCell) -> bool:
        return self.in_bounds(cell) and cell not in self.obstacles

    def neighbors(self, cell: GridCell, include_wait: bool = False) -> List[GridCell]:
        x, y = cell
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        result = [c for c in candidates if self.is_free(c)]
        if include_wait:
            result.append(cell)
        return result

    def free_cells(self) -> List[GridCell]:
        return [
            (x, y)
            for x in range(self.width)
            for y in range(self.height)
            if (x, y) not in self.obstacles
        ]

    def cell_to_world(self, cell: GridCell, z: float = 0.0) -> Tuple[float, float, float]:
        """Convert grid cell (x, y) to 3D world center coordinates in meters."""
        cx = (cell[0] + 0.5) * self.cell_size
        cy = (cell[1] + 0.5) * self.cell_size
        return (cx, cy, z)

    def world_to_cell(self, x: float, y: float) -> GridCell:
        gx = int(np.clip(np.floor(x / self.cell_size), 0, self.width - 1))
        gy = int(np.clip(np.floor(y / self.cell_size), 0, self.height - 1))
        return (gx, gy)

    def bfs_distances(self, source: GridCell) -> Dict[GridCell, int]:
        """Exact shortest-path grid distances from source to all reachable cells."""
        if source in self._dist_cache:
            return self._dist_cache[source]
        if not self.is_free(source):
            raise ValueError(f"Source cell {source} is blocked or out of bounds.")
        dist: Dict[GridCell, int] = {source: 0}
        queue: deque[GridCell] = deque([source])
        while queue:
            cur = queue.popleft()
            d = dist[cur]
            for nxt in self.neighbors(cur, include_wait=False):
                if nxt not in dist:
                    dist[nxt] = d + 1
                    queue.append(nxt)
        self._dist_cache[source] = dist
        return dist

    def shortest_path_length(self, start: GridCell, goal: GridCell) -> int:
        dists = self.bfs_distances(start)
        if goal not in dists:
            raise ValueError(f"No path between {start} and {goal}.")
        return dists[goal]

    def is_fully_connected(self) -> bool:
        cells = self.free_cells()
        if not cells:
            return False
        dists = self.bfs_distances(cells[0])
        return len(dists) == len(cells)


def build_default_warehouse() -> WarehouseMap:
    """Build the 15x11 structured warehouse with 12 shelving racks and narrow 1-cell aisles."""
    width, height = 15, 11
    cell_size = 1.0

    # 4 rack columns x 3 rack rows = 12 3D shelving blocks
    # Narrow 1-cell horizontal aisles at y in {0, 3, 7, 10}
    # Narrow 1-cell vertical aisles at x in {4, 7, 10}
    col_blocks = [(2, 3), (5, 6), (8, 9), (11, 12)]
    row_blocks = [(1, 2), (4, 6), (8, 9)]

    obstacles: Set[GridCell] = set()
    rack_blocks: List[Tuple[int, int, int, int]] = []
    for x0, x1 in col_blocks:
        for y0, y1 in row_blocks:
            rack_blocks.append((x0, y0, x1, y1))
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    obstacles.add((x, y))

    pickup_bays = [
        (0, 1), (0, 3), (0, 5), (0, 7), (0, 9),
        (4, 2), (4, 5), (4, 8),
        (7, 1), (7, 5), (7, 9),
        (10, 2), (10, 5), (10, 8),
        (14, 1), (14, 3), (14, 5), (14, 7), (14, 9),
    ]
    dropoff_stations = [
        (0, 0), (0, 2), (0, 4), (0, 6), (0, 8), (0, 10), (1, 0), (1, 10),
        (14, 0), (14, 2), (14, 4), (14, 6), (14, 8), (14, 10), (13, 0), (13, 10),
    ]

    # 8 AMR charging docks distributed around the warehouse perimeter
    start_cells = [
        (1, 1),
        (1, 9),
        (4, 0),
        (7, 0),
        (10, 10),
        (7, 10),
        (13, 1),
        (13, 9),
    ]

    wh = WarehouseMap(
        width=width,
        height=height,
        cell_size=cell_size,
        obstacles=obstacles,
        pickup_bays=pickup_bays,
        dropoff_stations=dropoff_stations,
        start_cells=start_cells,
        rack_blocks=rack_blocks,
    )
    assert wh.is_fully_connected(), "Warehouse free space must be fully connected."
    return wh


def generate_order_waves(
    warehouse: WarehouseMap,
    num_robots: int = 8,
    num_waves: int = 3,
    seed: int = 42,
) -> List[OrderWave]:
    """Generate deterministic multi-wave bi-directional orders across perimeter & interior bays."""
    rng = np.random.default_rng(seed)

    pickups_pool: List[GridCell] = [
        (0, 1), (0, 3), (0, 5), (0, 7), (0, 9),
        (4, 2), (4, 5), (4, 8),
        (7, 1), (7, 5), (7, 9),
        (10, 2), (10, 5), (10, 8),
        (14, 1), (14, 3), (14, 5), (14, 7), (14, 9),
    ]
    west_dropoffs: List[GridCell] = [(0, 0), (0, 2), (0, 4), (0, 6), (0, 8), (0, 10), (1, 0), (1, 10)]
    east_dropoffs: List[GridCell] = [(14, 0), (14, 2), (14, 4), (14, 6), (14, 8), (14, 10), (13, 0), (13, 10)]

    for cell in pickups_pool + west_dropoffs + east_dropoffs:
        assert warehouse.is_free(cell), f"Order endpoint {cell} is blocked."

    waves: List[OrderWave] = []
    order_id = 0
    for w in range(num_waves):
        picks = [pickups_pool[i] for i in rng.choice(len(pickups_pool), size=num_robots, replace=False)]
        wd = [west_dropoffs[i] for i in rng.permutation(len(west_dropoffs))]
        ed = [east_dropoffs[i] for i in rng.permutation(len(east_dropoffs))]

        orders: List[Order] = []
        wi, ei = 0, 0
        for p_cell in picks:
            if p_cell[0] < 7:
                d_cell = ed[ei]
                ei += 1
            elif p_cell[0] > 7:
                d_cell = wd[wi]
                wi += 1
            else:
                if ei <= wi:
                    d_cell = ed[ei]
                    ei += 1
                else:
                    d_cell = wd[wi]
                    wi += 1
            orders.append(Order(order_id=order_id, wave_id=w, pickup=p_cell, dropoff=d_cell))
            order_id += 1

        waves.append(OrderWave(wave_id=w, orders=tuple(orders)))

    return waves
