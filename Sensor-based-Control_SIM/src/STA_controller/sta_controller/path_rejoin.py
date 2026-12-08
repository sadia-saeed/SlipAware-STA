"""Bounded moving capture of a local reference curve, without a pose stop."""
import math

from .start_pose import ApproachCommand
from .super_twisting import wrap_angle


class PathRejoin:
    def __init__(self, max_v=.12, max_omega=.8, cross_gain=1.,
                 heading_gain=1.8, integral_gain=.8):
        if not all(math.isfinite(v) and v > 0 for v in
                   (max_v, max_omega, cross_gain, heading_gain, integral_gain)):
            raise ValueError('Path capture limits and gains must be finite and positive')
        self.max_v, self.max_omega = max_v, max_omega
        self.cross_gain, self.heading_gain = cross_gain, heading_gain
        self.integral_gain = integral_gain
        self.angular_bias = 0.

    def update(self, pose, reference, dt):
        if not all(math.isfinite(v) for v in (*pose, dt)) or dt <= 0:
            raise ValueError('Path capture requires finite pose and positive dt')
        dx, dy = pose[0]-reference.x, pose[1]-reference.y
        cross = -math.sin(reference.theta)*dx+math.cos(reference.theta)*dy
        curvature = reference.omega/max(reference.v, 1e-9)
        # Reserve turning authority for closing the error on tight bends.
        cruise = min(self.max_v, .65*self.max_omega/max(abs(curvature), 1e-9))
        correction = math.atan2(self.cross_gain*cross, cruise)
        error = wrap_angle(reference.theta-correction-pose[2])
        tangent_error = wrap_angle(pose[2]-reference.theta)
        # Face the forward path direction before translating. A positive
        # body speed alone can still travel backwards along the curve.
        v = cruise*max(0., math.cos(error)) if abs(tangent_error) < math.pi/2 else 0.
        tangent_rate = curvature*v*math.cos(tangent_error)/max(.25, 1-curvature*cross)
        correction_rate = (self.cross_gain/cruise)*v*math.sin(tangent_error)/(1+(self.cross_gain*cross/cruise)**2)
        feedforward = tangent_rate-correction_rate
        raw = feedforward+self.heading_gain*error+self.angular_bias
        omega = max(-self.max_omega, min(self.max_omega, raw))
        if abs(raw) <= self.max_omega or error*raw < 0:
            self.angular_bias = max(-.5*self.max_omega, min(.5*self.max_omega,
                self.angular_bias+self.integral_gain*error*dt))
        return ApproachCommand(v, omega, 'rejoin_path', math.hypot(dx, dy), error)
