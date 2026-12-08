"""Manufacturer ratings are provenance, not automatic force calibration."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from sta_controller.gazebo_disturbance import evaluate_trial, make_trial
from sta_controller.makita_blower import CATALOGUE, target_force_settings
from sta_controller.simulation_model import blower_wrench
from sta_controller.trajectory import FigureEight


def settings():
    s = yaml.safe_load((Path(__file__).parents[1]/'config/makita_dub184.yaml').read_text())
    s['blower_model']['assumed_rated_force_fraction'] = .1
    s['blower_model']['load_model'] = 'rated_point_force'
    s['pose_feedback'] = {'mode':'wheel_imu'}
    return s


def test_launch_config_uses_full_source_but_not_an_assumed_full_target_force():
    s = yaml.safe_load((Path(__file__).parents[1]/'config/makita_dub184.yaml').read_text())
    out = target_force_settings(s)
    assert out['disturbance']['force'] == 10.9
    assert out['disturbance']['load_model'] == 'mesh_jet'
    assert out['blower_model']['effective_target_force_n'] is None


def test_catalogue_fraction_is_explicitly_an_uncalibrated_load_case():
    s = settings()
    out = target_force_settings(s)
    assert out['disturbance']['force'] == pytest.approx(1.09)
    assert out['disturbance']['torque'] == [0., 0., 0.]
    assert out['disturbance']['boost_duration'] == 0.
    assert not out['blower_model']['hardware_equivalence_validated']
    assert out['blower_model']['force_basis'] == 'unmeasured_assumed_capture_fraction'
    assert out['blower_model']['catalogue']['rated_blowing_force_n'] == 10.9
    assert s['disturbance']['force'] == 0.  # The original configuration is retained.


def test_measured_force_takes_priority_over_catalogue_fraction():
    s = settings()
    s['blower_model']['measured_target_force_n'] = .72
    out = target_force_settings(s)
    assert out['disturbance']['force'] == .72
    assert out['blower_model']['force_basis'] == 'user_supplied_force_measurement'
    assert not out['blower_model']['hardware_equivalence_validated']


def test_makita_moments_come_only_from_the_application_point():
    _, trial = make_trial(settings(), assets_directory='/tmp/assets-resolved-later')
    b = trial['physical']['blower']
    assert b['force'] == pytest.approx(1.09)
    wrench = blower_wrench(b, (0., 0., 0.), (0., 0., 0., 1.), 12.)
    assert wrench == pytest.approx((0., 1.09, 0., -.03*1.09, 0., .05*1.09))
    assert trial['blower_model']['force_basis'] == 'unmeasured_assumed_capture_fraction'
    assert trial['wrench_hold_seconds'] == .15
    assert not trial['controller_overrides']['rejoin_on_pose_deviation']


def test_sustained_force_updates_bridge_a_missed_timer_tick():
    from sta_controller.gazebo_disturbance import covered_by_wrench
    assert covered_by_wrench(8., 8.25, [(8.,8.15), (8.1,8.25)])
    assert not covered_by_wrench(8., 8.15, [(8.,8.055), (8.1,8.155)])


@pytest.mark.parametrize('change', [dict(assumed_rated_force_fraction=-.1),
    dict(assumed_rated_force_fraction=1.1), dict(assumed_rated_force_fraction=float('nan')),
    dict(measured_target_force_n=-1.), dict(measured_target_force_n=float('inf'))])
def test_invalid_force_assumptions_are_rejected(change):
    s = settings()
    s['blower_model'].update(change)
    with pytest.raises(ValueError):
        target_force_settings(s)


@pytest.mark.parametrize('invisible_slip,visible_required,expected',
                         [(False, False, True), (False, True, False), (True, False, False)])
def test_capacity_assessment_accepts_maintained_tracking_but_not_invisible_slip(
        tmp_path, monkeypatch, invisible_slip, visible_required, expected):
    s = settings()
    s['evaluation']['require_visible_deviation'] = visible_required
    _, trial = make_trial(s, assets_directory='/tmp/assets-resolved-later')
    p = trial['controller_overrides']
    p.update(start_x=0., start_y=0.)
    metadata = dict(trial, controller_parameters=p)
    curve = FigureEight(frequency=p['trajectory_frequency']); curve.align(0., 0., 0.)
    times = np.r_[np.arange(0., curve.period, .1), curve.period]
    def write(name, value):
        (tmp_path/name).write_text(json.dumps(value))
    write('scenario.json', metadata)
    write('execution.json', dict(runner_failure='', launch_returncode=0))
    write('encoder_origin.json', dict(sim_time=0.))
    write('reference_epoch.json', dict(sim_time=0.))
    write('sta_test.status.json', dict(completed=True, fault='', reference_elapsed=curve.period,
                                     completed_path_phase=curve.period, tracking_error_events=[]))
    fields = ('sim_time','elapsed','xd','yd','theta_d','x','y','theta','v_cmd',
              'reference_elapsed','recovery_waiting','path_rejoining')
    with (tmp_path/'sta_test.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(fields)
        for t in times:
            r = curve.sample(float(t))
            writer.writerow((t,t,r.x,r.y,r.theta,r.x,r.y,r.theta,r.v,t,0,0))
    with (tmp_path/'ground_truth.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('sim_time','x_world','y_world','theta_world','vx_world','vy_world'))
        for t in times:
            r = curve.sample(float(t)); offset = .1 if invisible_slip and 8. <= t < 52. else 0.
            writer.writerow((t,r.x-offset*np.sin(r.theta),r.y+offset*np.cos(r.theta),r.theta,r.dx,r.dy))
    with (tmp_path/'blower.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(('start_time','duration','accepted'))
        writer.writerow((8.,44.,1))
    monkeypatch.setattr('sta_controller.gazebo_disturbance.report', lambda *args: None)
    result = evaluate_trial(tmp_path)
    assert result['passed'] is expected
    if invisible_slip:
        assert result['maximum_localization_error_during_window_m'] == pytest.approx(.1)
        assert result['maximum_estimated_target_error_during_window_m'] == 0.
    elif not visible_required:
        assert result['disturbance_outcome'] == 'tracking_maintained'
