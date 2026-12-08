"""Recovery regressions with delayed motors and native command quantization."""
import math

import pytest

from sta_controller.recovery_pose import RecoveryPoseAcquisition
from sta_controller.super_twisting import limit_command, wrap_angle


@pytest.mark.parametrize('initial', [(.04, .001, 0.), (-.04, .001, 0.), (.01, .06, .13)])
@pytest.mark.parametrize('motor_lag', [.15, .30])
@pytest.mark.parametrize('alignment_floor', [0., .25])
def test_brakes_then_returns_with_lag_without_turnaround_for_target_behind(initial, motor_lag, alignment_floor):
    acquisition = RecoveryPoseAcquisition(0., 0., 0., position_tolerance=.005,
                                          yaw_tolerance=.05, min_v=.015, min_omega=alignment_floor)
    pose, previous, measured, dt = list(initial), (.12, .03), (.14, .03), 1/30
    peak_heading, saw_reverse = abs(pose[2]), False
    for i in range(1800):
        stopped = (abs(previous[0]) < .003 and abs(previous[1]) < .02 and
                   abs(measured[0]) < .015 and abs(measured[1]) < .05)
        target = acquisition.update(pose, dt, stopped)
        if i == 0:
            assert target.phase == 'brake_recovery' and target.v == target.omega == 0.
        command = limit_command(target.v, target.omega, *previous, dt,
                                .18, 1.2, .15, 1., .16, .20)
        quantized = tuple(int(v*100)/100. for v in (command.v, command.omega))
        measured = tuple(old+(new-old)*dt/motor_lag for old, new in zip(measured, quantized))
        previous = command.v, command.omega
        v, w = measured
        saw_reverse |= v < -.01
        pose[0] += v*math.cos(pose[2])*dt
        pose[1] += v*math.sin(pose[2])*dt
        pose[2] = wrap_angle(pose[2]+w*dt)
        peak_heading = max(peak_heading, abs(pose[2]))
        if target.ready:
            break
    assert target.ready
    assert math.hypot(*pose[:2]) <= .005 and abs(pose[2]) <= .05
    if initial[0] > 0. and initial[1] == .001:
        assert saw_reverse and peak_heading < .2


def test_a_further_push_cannot_release_recovery_at_another_point():
    acquisition = RecoveryPoseAcquisition(0., 0., 0., position_tolerance=.005,
                                          yaw_tolerance=.05, min_v=.015)
    for _ in range(100):
        target = acquisition.update((.1, .1, 0.), 1/30, True)
        assert not target.ready
        assert acquisition.goal == (0., 0., 0.)
