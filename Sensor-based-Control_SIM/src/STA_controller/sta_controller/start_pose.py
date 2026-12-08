"""ROS-independent start-pose acquisition in an obstacle-free odometry frame."""
from dataclasses import dataclass
import math

from .super_twisting import wrap_angle


@dataclass(frozen=True)
class ApproachCommand:
    v: float
    omega: float
    phase: str
    distance: float
    heading_error: float
    ready: bool = False


class StartPoseAcquisition:
    def __init__(self, x, y, yaw, position_tolerance=0.03, yaw_tolerance=0.05,
                 max_v=0.08, max_omega=0.5, position_gain=0.6, yaw_gain=1.5,
                 settle_time=0.5, min_v=0.0, min_omega=0.0):
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise ValueError('Start pose must be finite')
        if not all(math.isfinite(v) and v > 0 for v in (
                position_tolerance, yaw_tolerance, max_v, max_omega,
                position_gain, yaw_gain, settle_time)):
            raise ValueError('Start-pose limits, gains and tolerances must be positive')
        if not math.isfinite(min_v) or not 0 <= min_v <= max_v:
            raise ValueError('Minimum approach speed must be finite and within [0, max_v]')
        if not math.isfinite(min_omega) or not 0 <= min_omega <= max_omega:
            raise ValueError('Minimum alignment speed must be finite and within [0, max_omega]')
        self.goal = (x, y, wrap_angle(yaw))
        self.position_tolerance = position_tolerance
        self.yaw_tolerance = yaw_tolerance
        self.max_v, self.max_omega = max_v, max_omega
        self.min_v = min_v
        self.min_omega = min_omega
        self.position_gain, self.yaw_gain = position_gain, yaw_gain
        self.settle_time = settle_time
        self.settled_for = 0.0

    def update(self, pose, dt, stopped):
        if not all(math.isfinite(v) for v in (*pose, dt)) or dt <= 0:
            raise ValueError('Approach requires a finite pose and positive dt')
        x, y, yaw = pose
        dx, dy = self.goal[0] - x, self.goal[1] - y
        distance = math.hypot(dx, dy)
        yaw_error = wrap_angle(self.goal[2] - yaw)
        if distance > self.position_tolerance:
            self.settled_for = 0.0
            bearing_error = wrap_angle(math.atan2(dy, dx) - yaw)
            omega = max(-self.max_omega, min(self.max_omega, self.yaw_gain * bearing_error))
            # Turn in place until facing the target; slow down near the goal.
            # The native OpenCR command interface quantizes linear velocity to
            # integer cm/s. Keep close-range commands above that dead zone when
            # a hardware minimum is configured; the outer slew limiter remains.
            speed = min(self.max_v, max(self.min_v, self.position_gain * distance))
            v = speed * math.cos(bearing_error) if abs(bearing_error) < 0.25 else 0.0
            return ApproachCommand(v, omega, 'go_to_start', distance, yaw_error)
        if abs(yaw_error) > self.yaw_tolerance:
            self.settled_for = 0.0
            # A proportional command can become too weak to turn the real
            # wheels before the heading enters tolerance. Apply a bounded
            # breakaway floor only during final in-place alignment. The ROS
            # adapter still applies the platform wheel and slew limits.
            omega = math.copysign(min(self.max_omega,
                max(self.min_omega, self.yaw_gain * abs(yaw_error))), yaw_error)
            return ApproachCommand(0.0, omega, 'align_start', distance, yaw_error)
        self.settled_for = self.settled_for + dt if stopped else 0.0
        return ApproachCommand(0.0, 0.0, 'settle_start', distance, yaw_error,
                               ready=self.settled_for >= self.settle_time)
