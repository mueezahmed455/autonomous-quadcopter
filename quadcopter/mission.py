from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .pid import PIDController
from .planner import Cell, OccupancyGrid, astar_path, path_length, simplify_path

Waypoint = tuple[float, float, float]


class MissionState(Enum):
    IDLE = "idle"
    NAVIGATING = "navigating"
    RTL = "rtl"
    COMPLETED = "completed"
    LANDED_RTL = "landed_rtl"
    DEPLETED = "depleted"


@dataclass(frozen=True)
class MissionConfig:
    dt: float = 0.25
    waypoint_tolerance: float = 0.5
    max_speed: float = 4.0
    battery_capacity_wh: float = 15.0
    hover_power_w: float = 140.0
    cruise_power_per_ms_w: float = 35.0
    rtl_reserve_margin: float = 1.25
    rtl_fixed_buffer_wh: float = 0.5
    max_steps: int = 2000

    def __post_init__(self) -> None:
        checks = (
            ("dt", self.dt, True),
            ("waypoint_tolerance", self.waypoint_tolerance, True),
            ("max_speed", self.max_speed, True),
            ("battery_capacity_wh", self.battery_capacity_wh, True),
            ("hover_power_w", self.hover_power_w, False),
            ("cruise_power_per_ms_w", self.cruise_power_per_ms_w, False),
            ("rtl_reserve_margin", self.rtl_reserve_margin, True),
            ("rtl_fixed_buffer_wh", self.rtl_fixed_buffer_wh, False),
        )
        for name, value, strict in checks:
            if not math.isfinite(value) or (value <= 0.0 if strict else value < 0.0):
                op = "> 0" if strict else ">= 0"
                raise ValueError(f"{name} must be finite and {op}, got {value!r}")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")


@dataclass(frozen=True)
class StepRecord:
    step: int
    time_s: float
    position: Waypoint
    target: Waypoint
    speed: float
    battery_wh: float
    estimated_rtl_wh: float
    state: MissionState


@dataclass(frozen=True)
class MissionResult:
    state: MissionState
    final_position: Waypoint
    remaining_battery_wh: float
    waypoints_reached: int
    rtl_triggered: bool
    rtl_trigger_step: int | None
    steps: int
    history: list[StepRecord]


def plan_mission_waypoints(
    grid: OccupancyGrid,
    start: Cell,
    goal: Cell,
    altitude: float = 10.0,
    cell_size_m: float = 20.0,
    allow_diagonal: bool = True,
) -> list[Waypoint] | None:
    if not math.isfinite(altitude) or not math.isfinite(cell_size_m) or cell_size_m <= 0.0:
        raise ValueError("altitude must be finite and cell_size_m must be finite and positive")
    raw_path = astar_path(grid, start, goal, allow_diagonal=allow_diagonal)
    if raw_path is None:
        return None
    simplified = simplify_path(raw_path)
    return [(x * cell_size_m, y * cell_size_m, altitude) for x, y in simplified]


def estimate_rtl_energy_wh(
    distance_m: float,
    config: MissionConfig,
) -> float:
    flight_time_h = (distance_m / config.max_speed) / 3600.0
    cruise_power_w = config.hover_power_w + config.cruise_power_per_ms_w * config.max_speed
    return cruise_power_w * flight_time_h * config.rtl_reserve_margin + config.rtl_fixed_buffer_wh


class MissionRunner:
    """Executes a waypoint mission with closed-loop PID kinematics and energy-aware RTL."""

    def __init__(
        self,
        home: Waypoint,
        waypoints: list[Waypoint],
        config: MissionConfig | None = None,
        grid: OccupancyGrid | None = None,
        cell_size_m: float = 20.0,
        allow_diagonal: bool = True,
        pid_gains: tuple[float, float, float] = (1.2, 0.05, 0.35),
    ) -> None:
        if not math.isfinite(cell_size_m) or cell_size_m <= 0.0:
            raise ValueError("cell_size_m must be finite and positive")
        self.home = home
        self.waypoints = list(waypoints)
        self.config = config or MissionConfig()
        self.grid = grid
        self.cell_size_m = cell_size_m
        self.allow_diagonal = allow_diagonal

        kp, ki, kd = pid_gains
        limit = (-self.config.max_speed, self.config.max_speed)
        self._pids = (
            PIDController(kp, ki, kd, integral_limit=2.0, output_limit=limit),
            PIDController(kp, ki, kd, integral_limit=2.0, output_limit=limit),
            PIDController(kp, ki, kd, integral_limit=2.0, output_limit=limit),
        )

        self.position: Waypoint = home
        self.battery_wh: float = self.config.battery_capacity_wh
        self.state: MissionState = MissionState.NAVIGATING if self.waypoints else MissionState.COMPLETED
        self._route: list[Waypoint] = list(self.waypoints)
        self._route_index = 0
        self.waypoints_reached = 0
        self.rtl_triggered = False
        self.rtl_trigger_step: int | None = None
        self._step_count = 0
        self.history: list[StepRecord] = []

    def _reset_pids(self) -> None:
        for pid in self._pids:
            pid.reset()

    def _position_to_cell(self, pos: Waypoint) -> Cell:
        assert self.grid is not None
        x = max(0, min(self.grid.width - 1, round(pos[0] / self.cell_size_m)))
        y = max(0, min(self.grid.height - 1, round(pos[1] / self.cell_size_m)))
        return (x, y)

    def _plan_rtl_route(self) -> list[Waypoint]:
        if self.grid is None:
            return [self.home]
        start_cell = self._position_to_cell(self.position)
        home_cell = self._position_to_cell(self.home)
        if not self.grid.is_free(start_cell) or not self.grid.is_free(home_cell):
            return [self.home]
        raw = astar_path(self.grid, start_cell, home_cell, allow_diagonal=self.allow_diagonal)
        if raw is None or len(raw) <= 1:
            return [self.home]
        simplified = simplify_path(raw)
        cruise_z = max(self.position[2], self.home[2])
        route = [(x * self.cell_size_m, y * self.cell_size_m, cruise_z) for x, y in simplified[1:]]
        route[-1] = self.home
        return route

    def _estimate_rtl_wh(self) -> float:
        if self.grid is None:
            dist = math.dist(self.position, self.home)
        else:
            start_cell = self._position_to_cell(self.position)
            home_cell = self._position_to_cell(self.home)
            raw = (
                astar_path(self.grid, start_cell, home_cell, allow_diagonal=self.allow_diagonal)
                if self.grid.is_free(start_cell) and self.grid.is_free(home_cell)
                else None
            )
            if raw is None:
                dist = math.dist(self.position, self.home)
            else:
                horiz_dist = path_length(raw) * self.cell_size_m
                vert_dist = abs(self.position[2] - self.home[2])
                dist = horiz_dist + vert_dist
        return estimate_rtl_energy_wh(dist, self.config)

    def _trigger_rtl(self) -> None:
        self.state = MissionState.RTL
        self.rtl_triggered = True
        self.rtl_trigger_step = self._step_count
        self._route = self._plan_rtl_route()
        self._route_index = 0
        self._reset_pids()

    def step(self) -> StepRecord:
        if self.state in (MissionState.COMPLETED, MissionState.LANDED_RTL, MissionState.DEPLETED):
            raise RuntimeError(f"mission already finished in state {self.state.value}")

        cfg = self.config
        self._step_count += 1
        rtl_wh = self._estimate_rtl_wh()

        if self.state == MissionState.NAVIGATING and self.battery_wh <= rtl_wh:
            self._trigger_rtl()

        target = self._route[self._route_index]
        vx = self._pids[0].update(target[0], self.position[0], cfg.dt)
        vy = self._pids[1].update(target[1], self.position[1], cfg.dt)
        vz = self._pids[2].update(target[2], self.position[2], cfg.dt)

        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        if speed > cfg.max_speed:
            scale = cfg.max_speed / speed
            vx *= scale
            vy *= scale
            vz *= scale
            speed = cfg.max_speed

        self.position = (
            self.position[0] + vx * cfg.dt,
            self.position[1] + vy * cfg.dt,
            self.position[2] + vz * cfg.dt,
        )

        power_w = cfg.hover_power_w + cfg.cruise_power_per_ms_w * speed
        energy_used_wh = power_w * (cfg.dt / 3600.0)
        self.battery_wh = max(0.0, self.battery_wh - energy_used_wh)

        if self.battery_wh <= 0.0:
            self.state = MissionState.DEPLETED
        elif math.dist(self.position, target) <= cfg.waypoint_tolerance:
            if self.state == MissionState.NAVIGATING:
                self.waypoints_reached += 1
            self._route_index += 1
            self._reset_pids()
            if self._route_index >= len(self._route):
                self.state = (
                    MissionState.LANDED_RTL if self.state == MissionState.RTL else MissionState.COMPLETED
                )

        record = StepRecord(
            step=self._step_count,
            time_s=round(self._step_count * cfg.dt, 4),
            position=self.position,
            target=target,
            speed=speed,
            battery_wh=self.battery_wh,
            estimated_rtl_wh=rtl_wh,
            state=self.state,
        )
        self.history.append(record)
        return record

    def run(self) -> MissionResult:
        while self.state in (MissionState.NAVIGATING, MissionState.RTL):
            if self._step_count >= self.config.max_steps:
                break
            self.step()
        return MissionResult(
            state=self.state,
            final_position=self.position,
            remaining_battery_wh=self.battery_wh,
            waypoints_reached=self.waypoints_reached,
            rtl_triggered=self.rtl_triggered,
            rtl_trigger_step=self.rtl_trigger_step,
            steps=self._step_count,
            history=list(self.history),
        )
