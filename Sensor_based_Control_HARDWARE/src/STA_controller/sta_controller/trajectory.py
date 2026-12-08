"""Analytic figure-eight reference and a rigid alignment to an odometry pose."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Reference:
    x: float
    y: float
    theta: float
    v: float
    omega: float
    dx: float
    dy: float
    ddx: float
    ddy: float


class FigureEight:
    def __init__(self, amplitude_x=0.5, amplitude_y=0.5, frequency=0.08):
        if not all(math.isfinite(v) and v > 0 for v in
                   (amplitude_x, amplitude_y, frequency)):
            raise ValueError('Trajectory amplitudes and frequency must be finite and positive')
        self.a, self.b, self.w = amplitude_x, amplitude_y, frequency
        self.origin = (amplitude_x, 0.0)
        self.rotation = 0.0

    @property
    def period(self):
        return 2.0 * math.pi / self.w

    @property
    def minimum_speed(self):
        # speed^2 / w^2 = a^2*s + 4*b^2*(1-2*s)^2, s=sin(w*t)^2.
        s = min(1.0, max(0.0, 0.5 - self.a**2 / (32.0 * self.b**2)))
        return self.w * math.sqrt(self.a**2*s + 4*self.b**2*(1-2*s)**2)

    def align(self, x, y, theta):
        """Map p(0)=(a,0), tangent pi/2, onto a supplied start pose."""
        if not all(math.isfinite(v) for v in (x, y, theta)):
            raise ValueError('Invalid alignment pose')
        self.origin = (x, y)
        self.rotation = theta - math.pi / 2.0

    def project_near(self, x, y, phase_hint, duration, window=2.0, min_phase=0.):
        """Nearest point on the local branch, without jumping across the eight.

        Search around recent progress rather than across the complete curve:
        both branches share the crossing position but represent different laps.
        min_phase excludes previously travelled reference phases when requested.
        """
        if (not all(math.isfinite(v) for v in (x, y, phase_hint, duration, window, min_phase)) or
                duration <= 0 or window <= 0 or not 0 <= phase_hint <= duration or
                not 0 <= min_phase <= duration):
            raise ValueError('Projection needs finite coordinates and valid phase bounds')
        low = max(min_phase, phase_hint-window)
        high = max(low, min(duration, phase_hint+window))
        def distance(phase):
            ref = self.sample(phase)
            return (ref.x-x)**2+(ref.y-y)**2
        points = [low+(high-low)*i/32 for i in range(33)]
        best = min(range(len(points)), key=lambda i: distance(points[i]))
        left, right = points[max(0, best-1)], points[min(32, best+1)]
        # Refine a bracket around the best sample, retaining boundary solutions.
        for _ in range(30):
            a, b = left+(right-left)/3., right-(right-left)/3.
            if distance(a) < distance(b):
                right = b
            else:
                left = a
        return min((low, high, points[best], (left+right)/2.), key=distance)

    def sample(self, t):
        if not math.isfinite(t):
            raise ValueError('Invalid reference time')
        a, b, w = self.a, self.b, self.w
        q = w*t
        x, y = a*math.cos(q), b*math.sin(2*q)
        dx, dy = -a*w*math.sin(q), 2*b*w*math.cos(2*q)
        ddx, ddy = -a*w*w*math.cos(q), -4*b*w*w*math.sin(2*q)
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        # Subtract the initial point before applying the same rotation to all derivatives.
        x, y = self.origin[0]+c*(x-a)-s*y, self.origin[1]+s*(x-a)+c*y
        dx, dy = c*dx-s*dy, s*dx+c*dy
        ddx, ddy = c*ddx-s*ddy, s*ddx+c*ddy
        speed2 = dx*dx+dy*dy
        if not math.isfinite(speed2) or speed2 < 1e-18:
            raise ValueError('Reference speed is numerically singular')
        return Reference(x, y, math.atan2(dy, dx), math.sqrt(speed2),
                         (dx*ddy-dy*ddx)/speed2, dx, dy, ddx, ddy)
