"""Smoothly start and stop along an unchanged geometric reference path."""
from dataclasses import replace
import math


class ReferenceTiming:
    def __init__(self, ramp_time=0.0):
        if not math.isfinite(ramp_time) or ramp_time < 0:
            raise ValueError('Reference ramp time must be finite and nonnegative')
        self.ramp_time = ramp_time

    def sample(self, trajectory, elapsed, duration, start_phase=0., start_at_rest=True):
        if (not all(math.isfinite(v) for v in (elapsed, duration, start_phase)) or
                duration <= 0 or not 0 <= start_phase <= duration):
            raise ValueError('Reference timing needs finite elapsed time and positive duration')
        end_phase = duration
        duration -= start_phase
        ramp = min(self.ramp_time, duration)
        if not start_at_rest and ramp > 0 and elapsed < duration+.5*ramp:
            # A path rejoin ends in motion. Continue at cruise speed and retain
            # the endpoint ramp, without inserting another start from rest.
            offset = max(0., elapsed)-(duration-.5*ramp)
            if offset < 0:
                phase, rate, acceleration = max(0., elapsed), 1., 0.
            else:
                angle = math.pi*offset/ramp
                phase = duration-.5*ramp+.5*(offset+ramp*math.sin(angle)/math.pi)
                rate = .5*(1+math.cos(angle))
                acceleration = -.5*math.pi*math.sin(angle)/ramp
        elif not start_at_rest and elapsed >= duration+.5*ramp:
            phase, rate, acceleration = duration, 0., 0.
        elif elapsed < 0:
            phase, rate, acceleration = 0., 0., 0.
        elif elapsed >= duration+ramp:
            phase, rate, acceleration = duration, 0., 0.
        elif ramp == 0:
            phase, rate, acceleration = elapsed, 1., 0.
        elif elapsed < ramp:
            angle = math.pi*elapsed/ramp
            phase = .5*(elapsed-ramp*math.sin(angle)/math.pi)
            rate = .5*(1-math.cos(angle))
            acceleration = .5*math.pi*math.sin(angle)/ramp
        elif elapsed < duration:
            phase, rate, acceleration = elapsed-.5*ramp, 1., 0.
        else:
            offset = elapsed-duration
            angle = math.pi*offset/ramp
            phase = duration-.5*ramp+.5*(offset+ramp*math.sin(angle)/math.pi)
            rate = .5*(1+math.cos(angle))
            acceleration = -.5*math.pi*math.sin(angle)/ramp
        # Subtracting a held phase, then adding it back, can round one ULP
        # below the endpoint. Completion must use the exact duration value.
        finished = elapsed >= duration+(ramp if start_at_rest else .5*ramp)
        phase = end_phase if finished else min(end_phase, start_phase+max(0., phase))
        ref = trajectory.sample(phase)
        return replace(ref, v=ref.v*rate, omega=ref.omega*rate,
                       dx=ref.dx*rate, dy=ref.dy*rate,
                       ddx=ref.ddx*rate*rate+ref.dx*acceleration,
                       ddy=ref.ddy*rate*rate+ref.dy*acceleration), phase
