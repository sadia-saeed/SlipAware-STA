"""Hardware software checks use synthetic fixtures; no physical robot is commanded."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import yaml

from sta_controller import hardware
from sta_controller.turtlebot3_controller import CSV_FIELDS, DEFAULTS, TurtleBotController


def arguments(tmp_path, operation='run', *extra):
    return hardware.parser().parse_args([operation,'--session','test01','--results-root',str(tmp_path),*extra])


def test_cli_defaults_override_and_hardware_yaml(tmp_path):
    args=arguments(tmp_path,'run','--k11','.13','--duration','2')
    p=hardware.parameters(args)
    assert p['use_sim_time'] is False and p['k11']==.13 and p['k12']==.01
    assert p['experiment_duration']==2 and p['max_linear_velocity']==.18
    assert p['max_angular_velocity']==1.2 and p['max_linear_acceleration']==.15
    assert p['trajectory_frequency']==.13 and not p['hold_on_pose_deviation']
    assert p['rejoin_on_pose_deviation']
    assert hardware.session_path(args)==tmp_path/'test01'
    for operation in ('check','calibrate','export'):
        assert arguments(tmp_path,operation).operation==operation


@pytest.mark.parametrize('overrides', [
    dict(disturbance_recovery=False),
    dict(timed_disturbance_linear_velocity=.13),
    dict(timed_disturbance_angular_velocity=.81),
    dict(timed_disturbance_linear_velocity=.12, timed_disturbance_angular_velocity=.4),
])
def test_invalid_timed_motion_is_rejected_before_controller_startup(overrides):
    p = dict(DEFAULTS, timed_disturbance=True, disturbance_recovery=True,
             max_linear_velocity=.12, max_angular_velocity=.8, max_wheel_speed=.14)
    p.update(overrides)
    with pytest.raises(ValueError, match='requires disturbance_recovery|exceeds configured platform'):
        TurtleBotController._validate_parameters(SimpleNamespace(p=p))


@pytest.mark.parametrize('tolerance', [0., -.01, .101, float('nan')])
def test_future_odom_tolerance_must_be_small_finite_and_positive(tolerance):
    p = dict(DEFAULTS, odom_future_tolerance=tolerance)
    with pytest.raises(ValueError, match='odom_future_tolerance'):
        TurtleBotController._validate_parameters(SimpleNamespace(p=p))


@pytest.mark.parametrize('option,value',[('--k11','nan'),('--k22','-1'),('--duration','-1')])
def test_bad_overrides_rejected(tmp_path,option,value):
    with pytest.raises(ValueError):hardware.parameters(arguments(tmp_path,'run',option,value))


def test_simulation_config_path_escape_and_yes_bypass_rejected(tmp_path):
    args=arguments(tmp_path);args.session='../escape'
    with pytest.raises(ValueError):hardware.session_path(args)
    args=arguments(tmp_path)
    p={'sta_controller':{'ros__parameters':{'use_sim_time':True}}}
    args.config=tmp_path/'bad.yaml';args.config.write_text(yaml.safe_dump(p))
    with pytest.raises(ValueError):hardware.parameters(args)
    with pytest.raises(SystemExit):arguments(tmp_path,'run','--yes')


@pytest.mark.parametrize('answers',[[''],['2'],['.5','unknown'],['.5','verified on supported wheels','wrong approval']])
def test_receiver_watchdog_or_operator_approval_missing_blocks_motion(monkeypatch,tmp_path,answers):
    iterator=iter(answers)
    monkeypatch.setattr(hardware,'ask_live',lambda *a:next(iterator))
    with pytest.raises(RuntimeError):hardware.approve(SimpleNamespace(),arguments(tmp_path))


def test_explicit_operator_approval_is_recorded_not_automatic_arming(monkeypatch,tmp_path):
    answers=iter(['.5','On-site supported-wheel timeout test on this robot','ARM run test01'])
    monkeypatch.setattr(hardware,'ask_live',lambda *a:next(answers))
    node=SimpleNamespace(motion_enabled=False,live_checks=lambda **k:None)
    record=hardware.approve(node,arguments(tmp_path))
    assert record['receiver_timeout_s']==.5 and not node.motion_enabled
    assert 'not independently verified' in record['verification_source']


def test_noninteractive_motion_is_blocked(monkeypatch):
    monkeypatch.setattr(hardware.sys.stdin,'isatty',lambda:False)
    with pytest.raises(RuntimeError):hardware.ask_live(None,'approve')


def fixture_calibration(path):
    with path.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(hardware.CAL_FIELDS)
        for index,name in enumerate(('forward','backward','left','right')):
            for t in (0,.1,1.9):
                v = (.03 if name=='forward' else -.03) if name in ('forward','backward') else 0
                w = (.15 if name=='left' else -.15) if name in ('left','right') else 0
                writer.writerow([100+index*2+t,index*2+t,name,v,w,v,w,v*t,0,w*t,
                                 v if t else 0,w if t else 0,100+index*2+t,0,.1])


def test_calibration_characteristics_use_native_odometry_only(tmp_path):
    path=tmp_path/'calibration.csv';fixture_calibration(path)
    result=hardware.calibration_summary(path)
    assert result['updates_applied'] is False
    assert result['motions']['forward']['observable_response_delay_s']==pytest.approx(.1)
    assert result['motions']['backward']['odom_forward_displacement_m']==pytest.approx(-.057)
    assert result['motions']['right']['odom_heading_change_rad']==pytest.approx(-.285)
    assert 'no independently measured' in result['measurement_source']


def test_export_real_plot_metrics_and_complete_zip(tmp_path):
    directory=tmp_path/'test01';directory.mkdir()
    fixture_calibration(directory/'calibration.csv')
    hardware.save(directory/'calibration_summary.json',hardware.calibration_summary(directory/'calibration.csv'))
    with (directory/'tracking.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=CSV_FIELDS);writer.writeheader()
        for i in range(50):
            t=i/30
            row=dict.fromkeys(CSV_FIELDS,0)
            row.update(sim_time=100+t,elapsed=t,dt=1/30,wall_time=t,odom_stamp=100+t,
                       xd=.01*t,x=.01*t-.01,e1=.01,v_cmd=.01,v_measured=.01,v_ref=.01)
            writer.writerow(row)
    (directory/'controller_parameters.yaml').write_text(yaml.safe_dump({'sta_controller':{'ros__parameters':
        dict(k11=.12,k12=.01,k21=.4,k22=.03)}}))
    hardware.save(directory/'experiment_metadata.json',{'fixture':'synthetic software test, not hardware measurements'})
    hardware.save(directory/'experiment_status.json',{'fixture':True})
    archive=hardware.export_session(directory)
    metrics=json.loads((directory/'tracking_metrics.json').read_text())
    assert metrics['position_m']['rms']==pytest.approx(.01)
    assert 'not independent' in metrics['measurement_source']
    assert (directory/'trajectory_comparison.png').read_bytes().startswith(b'\x89PNG')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and 'test01/trajectory_comparison.png' in z.namelist()
        assert not any(name.endswith('.zip') for name in z.namelist())
    assert json.loads((directory/'export_manifest.json').read_text())['missing_artifacts']==[]


def test_partial_export_does_not_invent_missing_measurements(tmp_path):
    directory=tmp_path/'test01';directory.mkdir()
    hardware.save(directory/'experiment_status.json',{'run':{'completed':False,'fault':'readiness rejected'}})
    archive=hardware.export_session(directory)
    assert archive.exists() and not (directory/'tracking.csv').exists()
    assert 'tracking.csv' in json.loads((directory/'export_manifest.json').read_text())['missing_artifacts']
