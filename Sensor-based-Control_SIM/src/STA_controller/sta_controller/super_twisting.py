"""ROS-independent implementation of Rochel et al. (2022), Eqs. (6)-(9),(14)-(15).

Forward Euler: output uses z[k]; the stored state is then advanced to z[k+1].
Platform saturation is external. Path rejoining may preserve the longitudinal
integral estimate while the projected target follows the robot along the curve.
"""

from dataclasses import dataclass
import math


def wrap_angle(angle):
    if not math.isfinite(angle):
        raise ValueError('Angle must be finite')
    return math.atan2(math.sin(angle), math.cos(angle))


def sign(value):
    return float((value > 0) - (value < 0))


def tracking_errors(pose, reference):
    x, y, theta = pose
    if not all(math.isfinite(v) for v in (*pose, reference.x, reference.y, reference.theta)):
        raise ValueError('Pose and reference must be finite')
    dx, dy = reference.x-x, reference.y-y
    c, s = math.cos(theta), math.sin(theta)
    return dx*c+dy*s, -dx*s+dy*c, wrap_angle(reference.theta-theta)


def lateral_function(e2, delta1, delta2):
    if not (math.isfinite(delta1) and 0 < delta1 < 1 and
            math.isfinite(delta2) and delta2 > 0 and math.isfinite(e2)):
        raise ValueError('Require finite e2, 0 < delta1 < 1, delta2 > 0')
    return -max(-delta1, min(delta1, delta2*e2))


@dataclass(frozen=True)
class Control:
    e1: float
    e2: float
    e3: float
    sigma1: float
    sigma2: float
    z1: float                 # State used in this output, z[k].
    z2: float
    z1_next: float
    z2_next: float
    u1: float
    u2: float
    v: float                  # Raw Eqs. (14),(15), before platform limits.
    omega: float


class SuperTwisting:
    def __init__(self, k11, k12, k21, k22, delta1=0.9, delta2=3.0):
        if not all(math.isfinite(k) and k > 0 for k in (k11, k12, k21, k22)):
            raise ValueError('All STA gains must be finite and strictly positive')
        lateral_function(0.0, delta1, delta2)
        self.k11, self.k12, self.k21, self.k22 = k11, k12, k21, k22
        self.delta1, self.delta2 = delta1, delta2
        self.reset()

    def reset(self):
        self.z1, self.z2 = 0.0, 0.0

    def update(self, pose, reference, dt, integrate_longitudinal=True):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be finite and strictly positive')
        e1, e2, e3 = tracking_errors(pose, reference)
        sigma1 = e1
        sigma2 = e3-math.asin(lateral_function(e2, self.delta1, self.delta2))
        z1, z2 = self.z1, self.z2
        u1 = -self.k11*math.sqrt(abs(sigma1))*sign(sigma1)+z1
        u2 = -self.k21*math.sqrt(abs(sigma2))*sign(sigma2)+z2
        # A projected path target follows the robot longitudinally. Preserve
        # that integral estimate during path rejoining instead of integrating
        # numerical along-path residuals; angular disturbance adaptation stays on.
        next1 = z1-self.k12*sign(sigma1)*dt if integrate_longitudinal else z1
        next2 = z2-self.k22*sign(sigma2)*dt
        v = reference.v*math.cos(e3)-u1
        omega = reference.omega-u2
        if not all(math.isfinite(a) for a in (u1, u2, next1, next2, v, omega)):
            raise ValueError('Non-finite controller output')
        self.z1, self.z2 = next1, next2
        return Control(e1, e2, e3, sigma1, sigma2, z1, z2, next1, next2, u1, u2, v, omega)


@dataclass(frozen=True)
class LimitedCommand:
    v: float
    omega: float
    velocity_limited: bool
    rate_limited: bool


def limit_command(v, omega, previous_v, previous_omega, dt,
                  max_v, max_omega, max_accel, max_angular_accel,
                  wheel_separation, max_wheel_speed):
    """Platform wrapper; conservative wheel envelope then component slew limits.

    All limits are symmetric. Convex interpolation from the previous feasible
    command preserves the wheel-speed bound while respecting both slew limits.
    """
    values = (v, omega, previous_v, previous_omega, dt, max_v, max_omega,
              max_accel, max_angular_accel, wheel_separation, max_wheel_speed)
    if not all(math.isfinite(a) for a in values) or min(values[4:]) <= 0:
        raise ValueError('Invalid command or limit')
    limited_v = max(-max_v, min(max_v, v))
    limited_w = max(-max_omega, min(max_omega, omega))
    wheel_peak = abs(limited_v)+0.5*wheel_separation*abs(limited_w)
    scale = min(1.0, max_wheel_speed/max(wheel_peak, 1e-15))
    limited_v, limited_w = limited_v*scale, limited_w*scale
    saturated = abs(limited_v-v) > 1e-12 or abs(limited_w-omega) > 1e-12
    dv, dw = limited_v-previous_v, limited_w-previous_omega
    blend = min(1.0, max_accel*dt/max(abs(dv), 1e-15),
                max_angular_accel*dt/max(abs(dw), 1e-15))
    return LimitedCommand(previous_v+blend*dv, previous_omega+blend*dw,
                          saturated, blend < 1.0)
