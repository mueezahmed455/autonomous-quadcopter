# autonomous-quadcopter

[![CI](https://github.com/mueezahmed455/autonomous-quadcopter/actions/workflows/ci.yml/badge.svg)](https://github.com/mueezahmed455/autonomous-quadcopter/actions/workflows/ci.yml)

High-level Python autonomy and mission-planning package using only the Python 3.10+ standard library.

## Scope

Host-side simulation and planning library only. Raspberry Pi 5 / Hailo-8L OpenCV perception pipelines and Pixhawk MAVLink serial links are hardware integrations that are not executed in this package.

## Modules

- `quadcopter/planner.py` — 2D occupancy-grid A* path planner (4/8-connected with corner-cutting prevention on diagonals), collinear path simplification, and Euclidean path length.
- `quadcopter/pid.py` — `PIDController` with finite-input and `dt > 0` validation, symmetric integral anti-windup clamping, output saturation, and derivative-on-measurement to prevent derivative kick on setpoint jumps.
- `quadcopter/mission.py` — `MissionRunner` stepping through planned waypoints with closed-loop PID kinematics, battery accounting, and automatic energy-aware RTL triggered when remaining battery meets the return-to-home reserve threshold (with obstacle-aware A* return routing when a grid is supplied).
- `quadcopter/demo.py` — runnable demonstration comparing a nominal mission and a low-battery RTL abort around obstacles.

## Usage

```bash
python3 -m quadcopter.demo
python3 -m unittest discover -v
```
