"""Fixed-pose recovery with braking and a forward/reverse return choice."""
import math
from dataclasses import replace

from .start_pose import ApproachCommand, StartPoseAcquisition
from .super_twisting import wrap_angle


class RecoveryPoseAcquisition(StartPoseAcquisition):
    def __init__(self, *args, allow_reverse=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_reverse = allow_reverse
        self.braking = True
        self.direction = None

    def update(self, pose, dt, stopped):
        if not all(math.isfinite(v) for v in (*pose, dt)) or dt <= 0:
            raise ValueError('Recovery requires a finite pose and positive dt')
        dx, dy = self.goal[0]-pose[0], self.goal[1]-pose[1]
        distance = math.hypot(dx, dy)
        yaw_error = wrap_angle(self.goal[2]-pose[2])
        if self.braking:
            self.settled_for = 0.
            if not stopped:
                return ApproachCommand(0., 0., 'brake_recovery', distance, yaw_error)
            self.braking = False
        if distance > self.position_tolerance:
            self.settled_for = 0.
            bearing = wrap_angle(math.atan2(dy, dx)-pose[2])
            if self.direction is None:
                self.direction = 1. if not self.allow_reverse or math.cos(bearing) >= 0. else -1.
            travel_error = wrap_angle(bearing if self.direction > 0. else bearing+math.pi)
            if self.allow_reverse and abs(travel_error) > math.pi/2:
                # An overshoot or further push can put the target behind our
                # chosen travel direction. Stop before selecting a new one.
                self.direction = None
                self.braking = True
                return ApproachCommand(0., 0., 'brake_recovery', distance, yaw_error)
            omega = max(-self.max_omega, min(self.max_omega, self.yaw_gain*travel_error))
            speed = min(self.max_v, max(self.min_v, self.position_gain*distance))
            v = self.direction*speed*math.cos(travel_error) if abs(travel_error) < .25 else 0.
            return ApproachCommand(v, omega, 'return_recovery', distance, yaw_error)
        if self.direction is not None and not stopped:
            # Do not begin final heading alignment while still rolling into
            # the small position acceptance region.
            self.settled_for = 0.
            return ApproachCommand(0., 0., 'brake_recovery', distance, yaw_error)
        self.direction = None
        command = super().update(pose, dt, stopped)
        return replace(command, phase='align_recovery' if command.phase == 'align_start' else 'settle_recovery')
