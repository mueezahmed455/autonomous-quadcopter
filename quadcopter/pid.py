from __future__ import annotations

import math


def _require_finite(value: float, name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


class PIDController:
    """PID controller with integral anti-windup, output clamping, and derivative-on-measurement."""

    def __init__(
        self,
        kp: float,
        ki: float = 0.0,
        kd: float = 0.0,
        integral_limit: float | None = None,
        output_limit: tuple[float, float] | None = None,
    ) -> None:
        self.kp = _require_finite(kp, "kp")
        self.ki = _require_finite(ki, "ki")
        self.kd = _require_finite(kd, "kd")

        if integral_limit is not None:
            limit = _require_finite(integral_limit, "integral_limit")
            if limit < 0.0:
                raise ValueError("integral_limit must be non-negative")
            self.integral_limit: float | None = limit
        else:
            self.integral_limit = None

        if output_limit is not None:
            low = _require_finite(output_limit[0], "output_limit[0]")
            high = _require_finite(output_limit[1], "output_limit[1]")
            if low > high:
                raise ValueError("output_limit lower bound must be <= upper bound")
            self.output_limit: tuple[float, float] | None = (low, high)
        else:
            self.output_limit = None

        self._integral = 0.0
        self._prev_measurement: float | None = None

    @property
    def integral(self) -> float:
        return self._integral

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_measurement = None

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        sp = _require_finite(setpoint, "setpoint")
        meas = _require_finite(measurement, "measurement")
        dt_val = _require_finite(dt, "dt")
        if dt_val <= 0.0:
            raise ValueError(f"dt must be positive, got {dt!r}")

        error = sp - meas
        integral = self._integral + error * dt_val
        if self.integral_limit is not None:
            integral = max(-self.integral_limit, min(self.integral_limit, integral))
        self._integral = integral

        # Derivative-on-measurement avoids derivative kick on setpoint jumps.
        if self._prev_measurement is None:
            derivative = 0.0
        else:
            derivative = -(meas - self._prev_measurement) / dt_val
        self._prev_measurement = meas

        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        if self.output_limit is not None:
            low, high = self.output_limit
            output = max(low, min(high, output))
        return output
