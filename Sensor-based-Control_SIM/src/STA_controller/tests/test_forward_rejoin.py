"""Replay recorded feedback to check target ordering, without commanding a robot."""
import csv
import json
import math
from pathlib import Path

import pytest

from sta_controller.disturbance_recovery import DisturbanceRecovery
from sta_controller.trajectory import FigureEight
from sta_controller.path_rejoin import PathRejoin


@pytest.mark.parametrize('stamp', ['20261120T160241_957827Z', '20261120T160527_809646Z'])
def test_latest_hardware_feedback_never_selects_an_earlier_recovery_phase(stamp):
    root = Path(__file__).parents[1].parents[1] / 'hardware_results'
    recording = root / f'sta_{stamp}.csv'
    if not recording.exists():
        pytest.skip('Local hardware feedback recording is not present')
    p = json.loads(recording.with_suffix('.json').read_text())['parameters']
    trajectory = FigureEight(p['trajectory_amplitude_x'], p['trajectory_amplitude_y'], p['trajectory_frequency'])
    trajectory.align(p['start_x'], p['start_y'], p['start_yaw'])
    recovery = DisturbanceRecovery(
        p['recovery_position_trigger'], p['recovery_heading_trigger'],
        p['recovery_position_tolerance'], p['recovery_heading_tolerance'],
        ramp_time=p['trajectory_ramp_time'], wait_time=0.,
        hold_on_pose_deviation=False, rejoin_on_pose_deviation=True,
        approach_options=dict(min_v=p['approach_min_linear_velocity']))
    previous_phase, capture_samples = 0., 0
    with recording.open() as handle:
        for row in csv.DictReader(handle):
            pose = tuple(float(row[k]) for k in ('x', 'y', 'theta'))
            stopped = (abs(float(row['v_cmd'])) < .003 and abs(float(row['omega_cmd'])) < .02 and
                       abs(float(row['v_measured'])) < .015 and abs(float(row['omega_measured'])) < .05)
            recovery.update(float(row['elapsed']), float(row['dt']), pose,
                            trajectory, trajectory.period, stopped)
            assert recovery.reference_elapsed >= previous_phase
            previous_phase = recovery.reference_elapsed
            if recovery.rejoining:
                capture_samples += 1
                assert recovery.reference_elapsed >= recovery.rejoin_phase_floor
                assert recovery.command.v >= 0.
    assert capture_samples
    for event in recovery.tracking_error_events:
        if event['departure_reference_elapsed'] < trajectory.period:
            assert event['first_target_reference_elapsed'] > max(
                event['departure_reference_elapsed'], event['path_progress_at_departure'])


@pytest.mark.parametrize('minimum', [-1., float('nan'), float('inf'), 100.])
def test_invalid_forward_projection_floor(minimum):
    trajectory = FigureEight()
    with pytest.raises(ValueError):
        trajectory.project_near(0., 0., 10., trajectory.period, min_phase=minimum)


@pytest.mark.parametrize('offset', [-.05, -.15, -.35])
def test_turns_toward_forward_tangent_before_driving_onto_older_path(offset):
    reference = FigureEight().sample(0.)
    pose = (reference.x-offset*math.sin(reference.theta),
            reference.y+offset*math.cos(reference.theta), reference.theta+2.)
    command = PathRejoin().update(pose, reference, 1/30)
    assert command.v == 0. and command.omega != 0.
