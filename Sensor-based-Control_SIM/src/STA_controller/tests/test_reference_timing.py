"""Analytic timing and synthetic unicycle checks, not hardware measurements."""
import math

import pytest

from sta_controller.reference_timing import ReferenceTiming
from sta_controller.trajectory import FigureEight
from sta_controller.disturbance_recovery import DisturbanceRecovery
from sta_controller.super_twisting import SuperTwisting, limit_command, wrap_angle


def test_full_path_starts_and_ends_at_rest_without_changing_geometry():
    trajectory, timing = FigureEight(), ReferenceTiming(2.)
    duration = trajectory.period
    first, phase = timing.sample(trajectory, 0., duration)
    assert phase == 0. and first.v == first.omega == 0.
    last, phase = timing.sample(trajectory, duration+2., duration)
    assert phase == duration and last.v == last.omega == 0.
    previous = -1.
    for index in range(1001):
        elapsed = (duration+2.)*index/1000
        ref, phase = timing.sample(trajectory, elapsed, duration)
        geometric = trajectory.sample(phase)
        assert phase >= previous
        assert (ref.x, ref.y, ref.theta) == (geometric.x, geometric.y, geometric.theta)
        assert 0 <= ref.v <= geometric.v+1e-12
        previous = phase


@pytest.mark.parametrize('elapsed', [.4, 1., 1.7, 2.5, 78., 79., 80.])
def test_reference_derivatives_match_time_scaled_positions(elapsed):
    trajectory, timing = FigureEight(), ReferenceTiming(2.)
    h = 1e-4
    a, _ = timing.sample(trajectory, elapsed-h, trajectory.period)
    b, _ = timing.sample(trajectory, elapsed+h, trajectory.period)
    ref, _ = timing.sample(trajectory, elapsed, trajectory.period)
    assert (b.x-a.x)/(2*h) == pytest.approx(ref.dx, abs=1e-7)
    assert (b.y-a.y)/(2*h) == pytest.approx(ref.dy, abs=1e-7)
    assert (b.dx-a.dx)/(2*h) == pytest.approx(ref.ddx, abs=1e-7)
    assert (b.dy-a.dy)/(2*h) == pytest.approx(ref.ddy, abs=1e-7)
    assert wrap_angle(b.theta-a.theta)/(2*h) == pytest.approx(ref.omega, abs=1e-7)


@pytest.mark.parametrize('push', [False, True])
def test_smooth_full_run_avoids_startup_lag_and_terminal_turnaround(push):
    trajectory = FigureEight(); trajectory.align(1., 1., 0.)
    recovery = DisturbanceRecovery(ramp_time=2.)
    controller = SuperTwisting(.12, .01, .4, .03)
    pose, previous, dt = [.997, .997, .02], (0., 0.), 1/30
    pushed, errors = False, []
    for index in range(5400):
        elapsed = index*dt
        if push and not pushed and recovery.reference_elapsed >= 20.:
            pose[0] -= .15*math.sin(pose[2])
            pose[1] += .15*math.cos(pose[2])
            pose[2] += .4
            pushed = True
        was_active = recovery.active
        ref = recovery.update(elapsed, dt, pose, trajectory, trajectory.period,
                              abs(previous[0]) < .003 and abs(previous[1]) < .02)
        if recovery.command is not None:
            raw = recovery.command.v, recovery.command.omega
        else:
            c = controller.update(pose, ref, dt)
            raw = c.v, c.omega
        if was_active and not recovery.active:
            controller.reset()
        command = limit_command(*raw, *previous, dt, .12, .8, .1, .6, .16, .14)
        assert abs(command.v-previous[0]) <= .1*dt+1e-12
        assert abs(command.omega-previous[1]) <= .6*dt+1e-12
        assert abs(command.v)+.08*abs(command.omega) <= .14+1e-12
        previous = command.v, command.omega
        errors.append((recovery.reference_elapsed, math.hypot(ref.x-pose[0], ref.y-pose[1])))
        pose[0] += command.v*math.cos(pose[2])*dt
        pose[1] += command.v*math.sin(pose[2])*dt
        pose[2] = wrap_angle(pose[2]+command.omega*dt)
        if recovery.complete:
            break
    assert recovery.complete and recovery.reference_elapsed == trajectory.period
    assert max(error for phase, error in errors if phase < 5.) < .02
    assert max(error for phase, error in errors if phase > trajectory.period-3.) < .02
    final = recovery.events[-1]
    assert final['reason'] == 'finish_alignment' and final['recovered']
    assert final['recovery_seconds'] < 2.
    assert final['peak_heading_error_rad'] < .1  # No terminal half-turn.
    assert pushed == push


@pytest.mark.parametrize('ramp', [-1., math.nan, math.inf])
def test_invalid_ramp(ramp):
    with pytest.raises(ValueError):
        ReferenceTiming(ramp)


@pytest.mark.parametrize('at_rest', [False, True])
def test_endpoint_is_exact_after_the_recorded_sequence_of_held_phases(at_rest):
    trajectory = FigureEight(frequency=.12)
    timing = ReferenceTiming(2.)
    # This held phase left the real run one ULP below its terminal phase.
    for phase in (10.3998122215271, 11.043583239308038, 12.60120391467223):
        ref, end = timing.sample(trajectory, 100., trajectory.period, phase, at_rest)
        assert end == trajectory.period
        assert ref.v == ref.omega == 0.


@pytest.mark.parametrize('start_phase', [20., 77.9, 78.53981633974483])
def test_resume_ramp_preserves_held_point_and_remaining_path(start_phase):
    trajectory, timing = FigureEight(), ReferenceTiming(2.)
    first, phase = timing.sample(trajectory, 0., trajectory.period, start_phase)
    held = trajectory.sample(start_phase)
    assert phase == start_phase
    assert (first.x, first.y, first.theta) == (held.x, held.y, held.theta)
    assert first.v == first.omega == 0.
    last, phase = timing.sample(trajectory, trajectory.period+2., trajectory.period, start_phase)
    assert phase == trajectory.period and last.v == last.omega == 0.
    h, elapsed = 1e-4, min(.3, (trajectory.period-start_phase)/2.)
    if elapsed:
        a, _ = timing.sample(trajectory, elapsed-h, trajectory.period, start_phase)
        b, _ = timing.sample(trajectory, elapsed+h, trajectory.period, start_phase)
        ref, _ = timing.sample(trajectory, elapsed, trajectory.period, start_phase)
        assert (b.x-a.x)/(2*h) == pytest.approx(ref.dx, abs=1e-7)
        assert (b.dx-a.dx)/(2*h) == pytest.approx(ref.ddx, abs=1e-7)


@pytest.mark.parametrize('elapsed', [0., .4, 29., 30.5, 31.2])
def test_moving_rejoin_resumes_without_a_zero_speed_ramp_and_still_stops_at_end(elapsed):
    trajectory, timing = FigureEight(), ReferenceTiming(2.)
    start = trajectory.period-30.
    ref, phase = timing.sample(trajectory, elapsed, trajectory.period, start, start_at_rest=False)
    if elapsed == 0.:
        assert phase == start and ref.v == trajectory.sample(start).v
    elif elapsed < 31.:
        h = 1e-4
        a, _ = timing.sample(trajectory, elapsed-h, trajectory.period, start, start_at_rest=False)
        b, _ = timing.sample(trajectory, elapsed+h, trajectory.period, start, start_at_rest=False)
        assert (b.x-a.x)/(2*h) == pytest.approx(ref.dx, abs=1e-7)
        assert (b.dx-a.dx)/(2*h) == pytest.approx(ref.ddx, abs=1e-7)
    else:
        assert phase == trajectory.period and ref.v == ref.omega == 0.
