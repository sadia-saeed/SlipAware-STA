"""Numerical start-pose acquisition tests; no physical hardware is commanded."""
import math

import pytest

from sta_controller.start_pose import StartPoseAcquisition
from sta_controller.super_twisting import limit_command, wrap_angle


@pytest.mark.parametrize('initial', [(0, 0, 0), (-0.5, 0.8, -2), (1.2, -0.6, 2.8),
                                    (0.5, 0, -math.pi / 2), (0.5, 0, math.pi / 2)])
def test_converges_from_different_initial_poses_with_platform_limits(initial):
    approach = StartPoseAcquisition(0.5, 0, math.pi / 2)
    pose = list(initial)
    previous = (0.0, 0.0)
    dt = 1 / 30
    for _ in range(5400):
        target = approach.update(pose, dt, abs(previous[0]) < .003 and abs(previous[1]) < .02)
        command = limit_command(target.v, target.omega, *previous, dt, .12, .8, .1, .6, .16, .14)
        assert abs(command.v) <= .12 and abs(command.omega) <= .8
        assert abs(command.v-previous[0]) <= .1 * dt + 1e-12
        assert abs(command.omega-previous[1]) <= .6 * dt + 1e-12
        assert abs(command.v) + .08 * abs(command.omega) <= .14 + 1e-12
        previous = command.v, command.omega
        if target.ready:
            break
        pose[0] += command.v * math.cos(pose[2]) * dt
        pose[1] += command.v * math.sin(pose[2]) * dt
        pose[2] = wrap_angle(pose[2] + command.omega * dt)
    else:
        pytest.fail('Acquisition did not converge within its 180 s budget')
    assert math.hypot(pose[0]-.5, pose[1]) <= .03
    assert abs(wrap_angle(pose[2] - math.pi / 2)) <= .05


def test_no_forward_motion_while_facing_away_and_no_early_heading_completion():
    approach = StartPoseAcquisition(.5, 0, math.pi / 2)
    command = approach.update((0, 0, math.pi), .033, True)
    assert command.v == 0 and command.phase == 'go_to_start' and not command.ready
    command = approach.update((.5, 0, 0), .033, True)
    assert command.v == 0 and command.phase == 'align_start' and not command.ready


def test_settle_requires_continuous_correct_pose_and_stopped_motion():
    approach = StartPoseAcquisition(.5, 0, math.pi / 2)
    pose = (.5, 0, math.pi / 2)
    for _ in range(4):
        assert not approach.update(pose, .1, True).ready
    assert not approach.update(pose, .1, False).ready
    assert not approach.update((.7, 0, math.pi / 2), .1, True).ready
    for _ in range(4):
        assert not approach.update(pose, .1, True).ready
    assert approach.update(pose, .1, True).ready


@pytest.mark.parametrize('initial', [(0., 0., 0.), (.9894, .9894, .7893)])
def test_tight_start_converges_with_native_integer_centimetre_commands(initial):
    approach = StartPoseAcquisition(1., 1., 0., position_tolerance=.005,
                                    yaw_tolerance=.03, min_v=.015)
    pose, previous = list(initial), (0., 0.)
    for _ in range(1800):
        raw = approach.update(pose, 1/30, abs(previous[0]) < .003 and abs(previous[1]) < .02)
        command = limit_command(raw.v, raw.omega, *previous, 1/30, .12, .8, .1, .6, .16, .14)
        assert abs(command.v-previous[0]) <= .1/30+1e-12
        assert abs(command.omega-previous[1]) <= .6/30+1e-12
        previous = command.v, command.omega
        # Native driver uses static_cast<int32_t>(velocity*100), truncating
        # toward zero before sending each channel to OpenCR.
        v, w = int(command.v*100)/100., int(command.omega*100)/100.
        pose[0] += v*math.cos(pose[2])/30
        pose[1] += v*math.sin(pose[2])/30
        pose[2] = wrap_angle(pose[2]+w/30)
        if raw.ready:
            break
    assert raw.ready
    assert math.hypot(pose[0]-1., pose[1]-1.) <= .005
    assert abs(wrap_angle(pose[2])) <= .03


def test_sub_centimetre_command_reproduces_the_reported_start_stall():
    approach = StartPoseAcquisition(1., 1., 0., position_tolerance=.005, yaw_tolerance=.03)
    pose = (.9894, .9894, .7893)
    command = approach.update(pose, 1/30, True)
    assert command.distance > .005 and not command.ready
    assert 0 < command.v < .01 and int(command.v*100) == 0
    fixed = StartPoseAcquisition(1., 1., 0., position_tolerance=.005,
                                 yaw_tolerance=.03, min_v=.015).update(pose, 1/30, True)
    assert int(fixed.v*100) > 0


@pytest.mark.parametrize('speed', [-.01, .09, math.nan])
def test_invalid_minimum_approach_speed(speed):
    with pytest.raises(ValueError):
        StartPoseAcquisition(1., 1., 0., min_v=speed)


@pytest.mark.parametrize('sign', [-1., 1.])
@pytest.mark.parametrize('motor_lag', [.15, .30])
def test_recorded_final_heading_stall_is_recovered_with_motor_dead_zone(sign, motor_lag):
    pose = [.496, .5004, sign * .093]
    original = StartPoseAcquisition(.5, .5, 0., position_tolerance=.005, yaw_tolerance=.03)
    # The latest hardware stopped rotating with ~0.14 rad/s requested.
    stalled = original.update(pose, 1/30, True)
    assert stalled.phase == 'align_start' and abs(stalled.omega) < .18
    fixed = StartPoseAcquisition(.5, .5, 0., position_tolerance=.005,
                                 yaw_tolerance=.05, min_omega=.25)
    previous, measured, dt = (0., 0.), 0., 1/30
    for _ in range(600):
        stopped = abs(previous[1]) < .02 and abs(measured) < .05
        target = fixed.update(pose, dt, stopped)
        command = limit_command(target.v, target.omega, *previous, dt,
                                .18, 1.2, .15, 1., .16, .20)
        assert abs(command.omega - previous[1]) <= dt + 1e-12
        previous = command.v, command.omega
        w = int(command.omega * 100) / 100.
        w = w if abs(w) >= .18 else 0.
        measured += (w - measured) * dt / motor_lag
        pose[2] = wrap_angle(pose[2] + measured * dt)
        if target.ready:
            break
    assert target.ready
    assert abs(pose[2]) <= .05
    assert abs(previous[1]) < .02 and abs(measured) < .05
    assert fixed.update(pose, dt, True).omega == 0.


@pytest.mark.parametrize('minimum', [-.1, .6, math.nan, math.inf])
def test_invalid_minimum_alignment_speed(minimum):
    with pytest.raises(ValueError):
        StartPoseAcquisition(.5, .5, 0., min_omega=minimum)
