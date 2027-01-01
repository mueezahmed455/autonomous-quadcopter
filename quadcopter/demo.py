from __future__ import annotations

from .mission import MissionConfig, MissionRunner, plan_mission_waypoints
from .planner import Cell, OccupancyGrid, astar_path, path_length, simplify_path

DEMO_MAP = [
    "............",
    ".###....##..",
    "...#....#...",
    "...#.##.#...",
    ".....#..#...",
    "..####..#...",
    "............",
    "............",
]


def _render_grid(grid: OccupancyGrid, path: list[Cell], start: Cell, goal: Cell) -> str:
    path_set = set(path)
    lines: list[str] = []
    for y in range(grid.height):
        chars: list[str] = []
        for x in range(grid.width):
            cell = (x, y)
            if cell == start:
                chars.append("S")
            elif cell == goal:
                chars.append("G")
            elif cell in grid.obstacles:
                chars.append("#")
            elif cell in path_set:
                chars.append("*")
            else:
                chars.append(".")
        lines.append("".join(chars))
    return "\n".join(lines)


def main() -> None:
    grid = OccupancyGrid.from_ascii(DEMO_MAP)
    start: Cell = (0, 0)
    goal: Cell = (11, 2)
    cell_size_m = 20.0
    altitude_m = 10.0

    raw_path = astar_path(grid, start, goal, allow_diagonal=True)
    if raw_path is None:
        raise RuntimeError("demo map has no collision-free path")
    simplified = simplify_path(raw_path)
    waypoints = plan_mission_waypoints(
        grid,
        start,
        goal,
        altitude=altitude_m,
        cell_size_m=cell_size_m,
        allow_diagonal=True,
    )
    assert waypoints is not None

    print("=== Planned 2D A* Path ===")
    print(_render_grid(grid, raw_path, start, goal))
    print(
        f"raw_cells={len(raw_path)} simplified_waypoints={len(simplified)} "
        f"distance_m={path_length(raw_path) * cell_size_m:.1f}"
    )

    home = (start[0] * cell_size_m, start[1] * cell_size_m, altitude_m)

    nominal_cfg = MissionConfig(battery_capacity_wh=15.0)
    nominal_result = MissionRunner(
        home=home,
        waypoints=waypoints,
        config=nominal_cfg,
        grid=grid,
        cell_size_m=cell_size_m,
    ).run()
    print(
        f"[nominal] state={nominal_result.state.value} steps={nominal_result.steps} "
        f"reached={nominal_result.waypoints_reached}/{len(waypoints)} "
        f"rtl={nominal_result.rtl_triggered} battery_wh={nominal_result.remaining_battery_wh:.2f}"
    )

    low_bat_cfg = MissionConfig(battery_capacity_wh=6.5)
    rtl_result = MissionRunner(
        home=home,
        waypoints=waypoints,
        config=low_bat_cfg,
        grid=grid,
        cell_size_m=cell_size_m,
    ).run()
    print(
        f"[low-battery] state={rtl_result.state.value} steps={rtl_result.steps} "
        f"reached={rtl_result.waypoints_reached}/{len(waypoints)} "
        f"rtl={rtl_result.rtl_triggered} trigger_step={rtl_result.rtl_trigger_step} "
        f"battery_wh={rtl_result.remaining_battery_wh:.2f}"
    )


if __name__ == "__main__":
    main()
