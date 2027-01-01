from __future__ import annotations

import math
import unittest

from quadcopter import (
    MissionConfig,
    MissionRunner,
    MissionState,
    OccupancyGrid,
    PIDController,
    astar_path,
    path_length,
    plan_mission_waypoints,
    simplify_path,
)


class TestAStarPlanner(unittest.TestCase):
    def test_4_connected_optimal_distance(self) -> None:
        grid = OccupancyGrid(width=5, height=4)
        path = astar_path(grid, (0, 0), (4, 3), allow_diagonal=False)
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (4, 3))
        self.assertAlmostEqual(path_length(path), 7.0, places=6)

    def test_8_connected_optimal_diagonal_distance(self) -> None:
        grid = OccupancyGrid(width=5, height=5)
        path = astar_path(grid, (0, 0), (4, 4), allow_diagonal=True)
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(len(path), 5)
        self.assertAlmostEqual(path_length(path), 4.0 * math.sqrt(2.0), places=6)

    def test_blocked_unreachable_goal_returns_none(self) -> None:
        grid = OccupancyGrid.from_ascii(
            [
                "...#.",
                "...#.",
                "####.",
                ".....",
            ]
        )
        self.assertIsNone(astar_path(grid, (0, 0), (4, 0), allow_diagonal=True))
        self.assertIsNone(astar_path(grid, (0, 0), (3, 0), allow_diagonal=True))
        self.assertIsNone(astar_path(grid, (3, 0), (0, 0), allow_diagonal=True))

    def test_diagonal_corner_cutting_blocked(self) -> None:
        grid = OccupancyGrid.from_ascii(
            [
                ".#.",
                "#..",
                "...",
            ]
        )
        path = astar_path(grid, (0, 0), (1, 1), allow_diagonal=True)
        self.assertIsNone(path)

    def test_diagonal_corner_cutting_routes_around(self) -> None:
        grid = OccupancyGrid.from_ascii(
            [
                ".#..",
                "#...",
                "....",
            ]
        )
        # Moving (0, 0) -> (1, 1) directly cuts between obstacles at (1, 0) and (0, 1).
        # With corner-cutting prevented, (0, 0) has zero free moves and is unreachable.
        self.assertIsNone(astar_path(grid, (0, 0), (3, 2), allow_diagonal=True))

        grid_open_corner = OccupancyGrid.from_ascii(
            [
                "..#.",
                ".#..",
                "....",
            ]
        )
        path = astar_path(grid_open_corner, (1, 0), (2, 1), allow_diagonal=True)
        self.assertIsNotNone(path)
        assert path is not None
        self.assertGreater(len(path), 2)
        for a, b in zip(path, path[1:]):
            if abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1:
                self.assertTrue(grid_open_corner.is_free((b[0], a[1])))
                self.assertTrue(grid_open_corner.is_free((a[0], b[1])))

    def test_simplify_path_removes_collinear_points(self) -> None:
        raw = [(0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (4, 3), (4, 4)]
        self.assertEqual(simplify_path(raw), [(0, 0), (2, 0), (4, 2), (4, 4)])

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            OccupancyGrid(width=0, height=3)
        grid = OccupancyGrid(width=3, height=3)
        with self.assertRaises(ValueError):
            astar_path(grid, (-1, 0), (2, 2))
        with self.assertRaises(ValueError):
            astar_path(grid, (0, 0), (3, 2))


class TestPIDController(unittest.TestCase):
    def test_step_convergence(self) -> None:
        pid = PIDController(kp=1.5, ki=0.2, kd=0.3, integral_limit=5.0, output_limit=(-10.0, 10.0))
        position = 0.0
        target = 10.0
        dt = 0.1
        for _ in range(400):
            velocity = pid.update(target, position, dt)
            position += velocity * dt
        self.assertAlmostEqual(position, target, places=2)

    def test_integral_anti_windup_clamp(self) -> None:
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0, integral_limit=2.5)
        for _ in range(20):
            out = pid.update(100.0, 0.0, 0.5)
        self.assertAlmostEqual(pid.integral, 2.5, places=6)
        self.assertAlmostEqual(out, 2.5, places=6)

        for _ in range(20):
            out = pid.update(-100.0, 0.0, 0.5)
        self.assertAlmostEqual(pid.integral, -2.5, places=6)
        self.assertAlmostEqual(out, -2.5, places=6)

    def test_output_saturation(self) -> None:
        pid = PIDController(kp=10.0, output_limit=(-3.0, 4.0))
        self.assertEqual(pid.update(10.0, 0.0, 0.1), 4.0)
        self.assertEqual(pid.update(-10.0, 0.0, 0.1), -3.0)

    def test_no_derivative_kick_on_setpoint_jump(self) -> None:
        pid = PIDController(kp=1.0, ki=0.0, kd=50.0)
        # First tick establishes _prev_measurement = 5.0
        self.assertAlmostEqual(pid.update(5.0, 5.0, 0.1), 0.0, places=6)
        # Large setpoint jump with unchanged measurement must produce zero derivative term.
        self.assertAlmostEqual(pid.update(15.0, 5.0, 0.1), 10.0, places=6)

    def test_invalid_dt_and_non_finite_rejected(self) -> None:
        pid = PIDController(kp=1.0, ki=0.1, kd=0.1)
        for bad_dt in (0.0, -0.1, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                pid.update(1.0, 0.0, bad_dt)
        for bad_val in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                pid.update(bad_val, 0.0, 0.1)
            with self.assertRaises(ValueError):
                pid.update(1.0, bad_val, 0.1)
        with self.assertRaises(ValueError):
            PIDController(kp=math.nan)
        with self.assertRaises(ValueError):
            PIDController(kp=1.0, output_limit=(5.0, 1.0))

    def test_reset_clears_state(self) -> None:
        pid = PIDController(kp=1.0, ki=1.0, kd=1.0, integral_limit=5.0)
        pid.update(10.0, 0.0, 0.5)
        self.assertGreater(pid.integral, 0.0)
        pid.reset()
        self.assertEqual(pid.integral, 0.0)
        # After reset, integral clamps at -5.0 and no prior-measurement derivative applies.
        self.assertAlmostEqual(pid.update(0.0, 100.0, 0.1), -100.0 + (-5.0), places=6)


class TestMissionRunner(unittest.TestCase):
    def test_nominal_mission_completes(self) -> None:
        grid = OccupancyGrid.from_ascii(
            [
                "......",
                ".###..",
                "......",
            ]
        )
        waypoints = plan_mission_waypoints(grid, (0, 0), (5, 2), altitude=10.0, cell_size_m=20.0)
        self.assertIsNotNone(waypoints)
        assert waypoints is not None
        result = MissionRunner(
            home=(0.0, 0.0, 10.0),
            waypoints=waypoints,
            config=MissionConfig(battery_capacity_wh=15.0),
            grid=grid,
            cell_size_m=20.0,
        ).run()
        self.assertEqual(result.state, MissionState.COMPLETED)
        self.assertFalse(result.rtl_triggered)
        self.assertEqual(result.waypoints_reached, len(waypoints))
        self.assertGreater(result.remaining_battery_wh, 0.0)
        self.assertLessEqual(math.dist(result.final_position, waypoints[-1]), 0.5)

    def test_low_battery_triggers_rtl_before_depletion(self) -> None:
        grid = OccupancyGrid.from_ascii(
            [
                "............",
                ".###....##..",
                "...#....#...",
                "...#.##.#...",
                ".....#..#...",
                "..####..#...",
                "............",
            ]
        )
        waypoints = plan_mission_waypoints(grid, (0, 0), (11, 2), altitude=10.0, cell_size_m=20.0)
        self.assertIsNotNone(waypoints)
        assert waypoints is not None
        home = (0.0, 0.0, 10.0)
        result = MissionRunner(
            home=home,
            waypoints=waypoints,
            config=MissionConfig(battery_capacity_wh=6.5),
            grid=grid,
            cell_size_m=20.0,
        ).run()
        self.assertTrue(result.rtl_triggered)
        self.assertIsNotNone(result.rtl_trigger_step)
        self.assertEqual(result.state, MissionState.LANDED_RTL)
        self.assertGreater(result.remaining_battery_wh, 0.0)
        self.assertLessEqual(math.dist(result.final_position, home), 0.5)

    def test_rtl_stays_outside_obstacles(self) -> None:
        grid = OccupancyGrid.from_ascii(
            [
                ".....",
                "####.",
                ".....",
            ]
        )
        home = (0.0, 0.0, 10.0)
        waypoints = [(80.0, 0.0, 10.0), (80.0, 40.0, 10.0), (0.0, 40.0, 10.0)]
        runner = MissionRunner(
            home=home,
            waypoints=waypoints,
            config=MissionConfig(battery_capacity_wh=5.0),
            grid=grid,
            cell_size_m=20.0,
        )
        result = runner.run()
        self.assertTrue(result.rtl_triggered)
        self.assertEqual(result.state, MissionState.LANDED_RTL)
        # Every RTL position sampled on the grid should remain off the solid wall row y=1, x in 0..3.
        for rec in result.history:
            cell = (round(rec.position[0] / 20.0), round(rec.position[1] / 20.0))
            if rec.state == MissionState.RTL:
                self.assertIn(cell, {(x, y) for y in range(grid.height) for x in range(grid.width)} - grid.obstacles)

    def test_empty_waypoints_complete_immediately(self) -> None:
        result = MissionRunner(home=(0.0, 0.0, 10.0), waypoints=[]).run()
        self.assertEqual(result.state, MissionState.COMPLETED)
        self.assertEqual(result.steps, 0)
        self.assertFalse(result.rtl_triggered)

    def test_invalid_mission_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MissionConfig(dt=0.0)
        with self.assertRaises(ValueError):
            MissionConfig(battery_capacity_wh=-1.0)
        with self.assertRaises(ValueError):
            MissionConfig(max_steps=0)


if __name__ == "__main__":
    unittest.main()
