"""
control/steering_control.py  &  control/throttle_control.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Vehicle Lateral & Longitudinal Controllers
──────────────────────────────────────────
SteeringController  — PID + Stanley geometric method fusion.
ThrottleController  — PID cruise controller with AEB (auto emergency brake).
VehicleController   — High-level wrapper that combines both.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

from control.pid_controller import PIDController


# ────────────────────────────────────────────────────────────
# Data Structures
# ────────────────────────────────────────────────────────────

@dataclass
class ControlOutput:
    throttle: float = 0.0   # 0.0 → 1.0
    brake:    float = 0.0   # 0.0 → 1.0
    steer:    float = 0.0   # –1.0 → +1.0  (left negative)
    reverse:  bool  = False

    def to_dict(self) -> dict:
        return {
            "throttle": round(self.throttle, 4),
            "brake":    round(self.brake, 4),
            "steer":    round(self.steer, 4),
            "reverse":  self.reverse,
        }


# ────────────────────────────────────────────────────────────
# Steering Controller
# ────────────────────────────────────────────────────────────

class SteeringController:
    """
    Lateral controller combining:
      • PID on cross-track error
      • Stanley method for geometric path tracking

    Parameters
    ----------
    Kp, Ki, Kd      : PID gains on heading error.
    stanley_k       : Stanley gain (tune for speed).
    max_steer       : Max steering angle (normalised, ±1).
    wheelbase_m     : Vehicle wheelbase (metres).
    """

    def __init__(
        self,
        Kp: float = 0.9,
        Ki: float = 0.002,
        Kd: float = 0.3,
        stanley_k: float = 0.5,
        max_steer: float = 1.0,
        wheelbase_m: float = 2.9,
    ) -> None:
        self._pid = PIDController(
            Kp=Kp, Ki=Ki, Kd=Kd,
            setpoint=0.0,        # Error = 0 desired
            output_min=-max_steer,
            output_max=max_steer,
        )
        self.stanley_k  = stanley_k
        self.max_steer  = max_steer
        self.wheelbase  = wheelbase_m

    # ── Public API ───────────────────────────────────────────

    def compute(
        self,
        heading_error_deg: float,
        cross_track_error_m: float = 0.0,
        speed_ms: float = 1.0,
        use_stanley: bool = True,
    ) -> float:
        """
        Compute normalised steering output.

        Parameters
        ----------
        heading_error_deg   : Difference between desired and actual heading (°).
        cross_track_error_m : Lateral distance from path (+ = left of path).
        speed_ms            : Current vehicle speed (m/s), for Stanley.
        use_stanley         : Blend PID with Stanley correction.

        Returns
        -------
        steer : float in [–1, +1]
        """
        # PID on heading error
        pid_steer = self._pid.compute(heading_error_deg)

        if not use_stanley or speed_ms < 0.5:
            return float(max(-self.max_steer, min(self.max_steer, pid_steer)))

        # Stanley correction: arctan(k · e / v)
        stanley_correction = math.degrees(
            math.atan2(self.stanley_k * cross_track_error_m, speed_ms + 1e-6)
        )
        # Normalise Stanley correction to [–1, +1]
        stanley_norm = stanley_correction / 45.0

        # Blend: 60% PID, 40% Stanley
        steer = 0.6 * pid_steer + 0.4 * stanley_norm
        return float(max(-self.max_steer, min(self.max_steer, steer)))

    def reset(self) -> None:
        self._pid.reset()

    @property
    def pid_state(self):
        return self._pid.state


# ────────────────────────────────────────────────────────────
# Throttle Controller
# ────────────────────────────────────────────────────────────

class ThrottleController:
    """
    Longitudinal controller: speed regulation + AEB.

    Parameters
    ----------
    Kp, Ki, Kd          : PID gains on speed error.
    max_throttle        : Max throttle output.
    max_brake           : Max brake output.
    aeb_threshold_m     : Distance (m) at which AEB fires.
    comfort_decel_ms2   : Target deceleration for comfort braking (m/s²).
    """

    def __init__(
        self,
        Kp: float = 0.3,
        Ki: float = 0.01,
        Kd: float = 0.05,
        max_throttle: float = 0.75,
        max_brake: float = 1.0,
        aeb_threshold_m: float = 4.0,
        comfort_decel_ms2: float = 3.0,
    ) -> None:
        self._pid = PIDController(
            Kp=Kp, Ki=Ki, Kd=Kd,
            setpoint=0.0,
            output_min=-max_brake,
            output_max=max_throttle,
            derivative_tau=0.1,
        )
        self.max_throttle    = max_throttle
        self.max_brake       = max_brake
        self.aeb_dist        = aeb_threshold_m
        self.comfort_decel   = comfort_decel_ms2
        self._aeb_active     = False

    # ── Public API ───────────────────────────────────────────

    def compute(
        self,
        current_speed_kmh: float,
        target_speed_kmh: float,
        obstacle_distance_m: float = 999.0,
        brake_override: float = 0.0,
    ) -> tuple[float, float]:
        """
        Compute throttle and brake for given speed setpoint.

        Parameters
        ----------
        current_speed_kmh   : Measured speed (km/h).
        target_speed_kmh    : Desired speed (km/h).
        obstacle_distance_m : Distance to nearest obstacle (m).
        brake_override      : External brake request [0–1].

        Returns
        -------
        (throttle, brake) : Both in [0.0, 1.0]
        """
        # AEB check
        if obstacle_distance_m < self.aeb_dist:
            self._aeb_active = True
            return 0.0, self.max_brake

        self._aeb_active = False

        # Comfort braking for soft stop
        if brake_override > 0.0:
            return 0.0, float(min(brake_override, self.max_brake))

        # PID speed control
        self._pid.setpoint = target_speed_kmh
        raw = self._pid.compute(current_speed_kmh)

        if raw >= 0:
            throttle = min(raw, self.max_throttle)
            brake    = 0.0
        else:
            throttle = 0.0
            brake    = min(-raw, self.max_brake)

        return float(throttle), float(brake)

    @property
    def aeb_active(self) -> bool:
        return self._aeb_active

    def reset(self) -> None:
        self._pid.reset()

    @property
    def pid_state(self):
        return self._pid.state


# ────────────────────────────────────────────────────────────
# Combined Vehicle Controller
# ────────────────────────────────────────────────────────────

class VehicleController:
    """
    High-level controller combining steering and throttle controllers.

    Takes a `DriveCommand` from the decision engine and outputs
    a `ControlOutput` directly applicable to CARLA vehicle.apply_control().
    """

    def __init__(
        self,
        steer_Kp: float = 0.9,
        steer_Ki: float = 0.002,
        steer_Kd: float = 0.3,
        throttle_Kp: float = 0.3,
        throttle_Ki: float = 0.01,
        throttle_Kd: float = 0.05,
        cruise_speed_kmh: float = 30.0,
        max_steer: float = 1.0,
        aeb_dist_m: float = 4.0,
    ) -> None:
        self.steering = SteeringController(
            Kp=steer_Kp, Ki=steer_Ki, Kd=steer_Kd, max_steer=max_steer
        )
        self.throttle = ThrottleController(
            Kp=throttle_Kp, Ki=throttle_Ki, Kd=throttle_Kd,
            aeb_threshold_m=aeb_dist_m,
        )
        self.cruise_speed = cruise_speed_kmh

    def control(
        self,
        current_speed_kmh: float,
        target_speed_kmh: float,
        heading_error_deg: float,
        cross_track_error_m: float = 0.0,
        obstacle_dist_m: float = 999.0,
        brake_override: float = 0.0,
    ) -> ControlOutput:
        """Compute full vehicle control output."""
        speed_ms = current_speed_kmh / 3.6

        steer = self.steering.compute(
            heading_error_deg=heading_error_deg,
            cross_track_error_m=cross_track_error_m,
            speed_ms=speed_ms,
        )

        thr, brk = self.throttle.compute(
            current_speed_kmh=current_speed_kmh,
            target_speed_kmh=target_speed_kmh,
            obstacle_distance_m=obstacle_dist_m,
            brake_override=brake_override,
        )

        return ControlOutput(throttle=thr, brake=brk, steer=steer)

    def reset(self) -> None:
        self.steering.reset()
        self.throttle.reset()

    @property
    def aeb_active(self) -> bool:
        return self.throttle.aeb_active


# ────────────────────────────────────────────────────────────
# Quick Test
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ctrl = VehicleController()

    scenarios = [
        dict(current_speed_kmh=0,  target_speed_kmh=30,  heading_error_deg=0,   obstacle_dist_m=100),
        dict(current_speed_kmh=20, target_speed_kmh=30,  heading_error_deg=5,   obstacle_dist_m=100),
        dict(current_speed_kmh=30, target_speed_kmh=30,  heading_error_deg=-10, obstacle_dist_m=100),
        dict(current_speed_kmh=30, target_speed_kmh=0,   heading_error_deg=0,   obstacle_dist_m=3.5),  # AEB
        dict(current_speed_kmh=25, target_speed_kmh=0,   heading_error_deg=0,   brake_override=0.8),
    ]

    print("=" * 65)
    print(f"{'Speed':>6} {'Target':>7} {'HdgErr':>8} {'Steer':>7} {'Throttle':>9} {'Brake':>7}")
    print("-" * 65)
    for s in scenarios:
        out = ctrl.control(**s)
        print(
            f"{s['current_speed_kmh']:>6.1f} "
            f"{s['target_speed_kmh']:>7.1f} "
            f"{s.get('heading_error_deg',0):>8.2f} "
            f"{out.steer:>7.4f} "
            f"{out.throttle:>9.4f} "
            f"{out.brake:>7.4f}"
            + (" ◄ AEB" if ctrl.aeb_active else "")
        )
    print("=" * 65)
