from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

Cell = tuple[int, int]

_CARDINAL_STEPS: tuple[Cell, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAGONAL_STEPS: tuple[Cell, ...] = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class OccupancyGrid:
    """2D grid where (x, y) indexes column x and row y."""

    width: int
    height: int
    obstacles: frozenset[Cell] = frozenset()

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("grid width and height must be positive")
        for x, y in self.obstacles:
            if not (0 <= x < self.width and 0 <= y < self.height):
                raise ValueError(f"obstacle {(x, y)} is out of bounds")

    @classmethod
    def from_ascii(cls, rows: list[str]) -> OccupancyGrid:
        if not rows or not rows[0]:
            raise ValueError("grid rows must be non-empty")
        width = len(rows[0])
        obstacles: set[Cell] = set()
        for y, row in enumerate(rows):
            if len(row) != width:
                raise ValueError("all grid rows must have equal length")
            for x, ch in enumerate(row):
                if ch == "#":
                    obstacles.add((x, y))
                elif ch != ".":
                    raise ValueError(f"unexpected grid character {ch!r} at {(x, y)}")
        return cls(width=width, height=len(rows), obstacles=frozenset(obstacles))

    def in_bounds(self, cell: Cell) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def is_free(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and cell not in self.obstacles


def _heuristic(a: Cell, b: Cell, allow_diagonal: bool) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    if allow_diagonal:
        return dx + dy + (_SQRT2 - 2.0) * min(dx, dy)
    return float(dx + dy)


def _neighbors(grid: OccupancyGrid, cell: Cell, allow_diagonal: bool) -> list[tuple[Cell, float]]:
    x, y = cell
    result: list[tuple[Cell, float]] = []
    for dx, dy in _CARDINAL_STEPS:
        nxt = (x + dx, y + dy)
        if grid.is_free(nxt):
            result.append((nxt, 1.0))
    if allow_diagonal:
        for dx, dy in _DIAGONAL_STEPS:
            nxt = (x + dx, y + dy)
            # Block diagonal moves that squeeze past adjacent obstacle corners.
            if grid.is_free(nxt) and grid.is_free((x + dx, y)) and grid.is_free((x, y + dy)):
                result.append((nxt, _SQRT2))
    return result


def astar_path(
    grid: OccupancyGrid,
    start: Cell,
    goal: Cell,
    allow_diagonal: bool = True,
) -> list[Cell] | None:
    if not grid.in_bounds(start):
        raise ValueError(f"start {start} is out of bounds")
    if not grid.in_bounds(goal):
        raise ValueError(f"goal {goal} is out of bounds")
    if not grid.is_free(start) or not grid.is_free(goal):
        return None
    if start == goal:
        return [start]

    counter = 0
    open_heap: list[tuple[float, int, Cell]] = [(_heuristic(start, goal, allow_diagonal), counter, start)]
    came_from: dict[Cell, Cell] = {}
    g_score: dict[Cell, float] = {start: 0.0}
    closed: set[Cell] = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        closed.add(current)
        current_g = g_score[current]

        for nxt, step_cost in _neighbors(grid, current, allow_diagonal):
            if nxt in closed:
                continue
            tentative_g = current_g + step_cost
            if tentative_g < g_score.get(nxt, math.inf):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                counter += 1
                f_score = tentative_g + _heuristic(nxt, goal, allow_diagonal)
                heapq.heappush(open_heap, (f_score, counter, nxt))

    return None


def simplify_path(path: list[Cell]) -> list[Cell]:
    """Remove intermediate points that are collinear in the same direction."""
    if len(path) <= 2:
        return list(path)
    simplified = [path[0]]
    for idx in range(1, len(path) - 1):
        prev_pt = simplified[-1]
        curr_pt = path[idx]
        next_pt = path[idx + 1]
        dx1, dy1 = curr_pt[0] - prev_pt[0], curr_pt[1] - prev_pt[1]
        dx2, dy2 = next_pt[0] - curr_pt[0], next_pt[1] - curr_pt[1]
        collinear_same_dir = (dx1 * dy2 - dy1 * dx2 == 0) and (dx1 * dx2 + dy1 * dy2 > 0)
        if not collinear_same_dir:
            simplified.append(curr_pt)
    simplified.append(path[-1])
    return simplified


def path_length(path: list[Cell]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))
