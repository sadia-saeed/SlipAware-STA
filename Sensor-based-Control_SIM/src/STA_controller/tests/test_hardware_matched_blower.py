"""Physical/Gazebo comparison must preserve direction, driver and control mode."""
from copy import deepcopy
import math
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from sta_controller.gazebo_disturbance import make_trial
from sta_controller.simulation_model import Actuator,blower_wrench,read_config
from sta_controller.gazebo_disturbance import evaluate_trial
from sta_controller.trajectory import FigureEight


PACKAGE=Path(__file__).parents[1]


def test_front_profile_matches_physical_blower_control_and_pose_source():
    settings=yaml.safe_load((PACKAGE/'config/makita_dub184_hardware_match.yaml').read_text())
    _,trial=make_trial(settings,assets_directory='/tmp/assets-resolved-later')
    hardware=yaml.safe_load((PACKAGE/'config/controller_hardware.yaml').read_text())['sta_controller']['ros__parameters']
    p=trial['controller_overrides']
    assert trial['pose_feedback']['mode']=='wheel_imu'
    assert p['odom_topic']==hardware['odom_topic']=='/odom'
    assert p['rejoin_on_pose_deviation'] and not p['hold_on_pose_deviation']
    assert p['recovery_wait_time']==0.
    for key in ['k11','k12','k21','k22','max_linear_velocity','max_angular_velocity','max_wheel_speed']:
        assert p[key]==hardware[key]
    b=trial['physical']['blower']
    assert b['direction_frame']=='body' and b['direction']==[-1.,0.,0.]
    assert b['continuous_until_finish']
    assert trial['physical']['command_resolution_v']==.01
    assert trial['physical']['command_resolution_w']==.01


@pytest.mark.parametrize('value,expected',[(.009,0.),(-.009,0.),(.019,.01),(-.019,-.01),(.12,.12)])
def test_simulation_has_the_same_integer_command_dead_zone_as_the_driver(value,expected):
    p=deepcopy(read_config(PACKAGE)['nominal'])
    p.update(command_resolution_v=.01,command_resolution_w=.01,command_latency=0.,motor_tau_v=0.,motor_tau_w=0.)
    actuator=Actuator(p);actuator.push(0.,value,value);actuator.update(0.,.01)
    assert actuator.target==pytest.approx((expected,expected))


@pytest.mark.parametrize('heading',[0.,math.pi/2,math.pi])
def test_front_load_keeps_opposing_robot_forward_after_the_old_52_second_end(heading):
    b=deepcopy(read_config(PACKAGE)['nominal']['blower'])
    b.update(enabled=True,force=2.,start=8.,duration=44.,continuous_until_finish=True,
             direction=[-1.,0.,0.],direction_frame='body',offset_from_com=[0.,0.,0.])
    q=(0.,0.,math.sin(heading/2),math.cos(heading/2))
    forward=(math.cos(heading),math.sin(heading))
    for time in [8.,52.,100.]:
        force=blower_wrench(b,(0.,0.,0.),q,time)
        assert force[0]*forward[0]+force[1]*forward[1]==pytest.approx(-2.)
    assert blower_wrench(b,(0.,0.,0.),q,7.)==(0.,)*6


@pytest.mark.parametrize('stall,endpoint_slip,expected',[(False,False,True),(True,False,False),(False,True,False)])
def test_continuous_force_allows_final_braking_but_rejects_midpath_stall_or_false_endpoint(
        tmp_path,monkeypatch,stall,endpoint_slip,expected):
    settings=yaml.safe_load((PACKAGE/'config/makita_dub184_hardware_match.yaml').read_text())
    settings['blower_model']['load_model']='rated_point_force'
    _,metadata=make_trial(settings,assets_directory='/tmp/assets-resolved-later')
    p=metadata['controller_overrides'];p.update(start_x=0.,start_y=0.)
    metadata['controller_parameters']=p
    curve=FigureEight(p['trajectory_amplitude_x'],p['trajectory_amplitude_y'],p['trajectory_frequency'])
    curve.align(0.,0.,0.)
    times=np.r_[np.arange(0.,curve.period,.1),curve.period]
    for name,value in [('scenario.json',metadata),('execution.json',dict(runner_failure='',launch_returncode=0)),
                       ('encoder_origin.json',dict(sim_time=0.)),('reference_epoch.json',dict(sim_time=0.)),
                       ('sta_test.status.json',dict(completed=True,fault='',tracking_error_events=[]))]:
        (tmp_path/name).write_text(json.dumps(value))
    fields=['sim_time','elapsed','xd','yd','theta_d','x','y','theta','v_cmd','reference_elapsed','recovery_waiting','path_rejoining']
    with (tmp_path/'sta_test.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(fields)
        for t in times:
            ref=curve.sample(float(t));v=0. if t>=curve.period-1. else ref.v
            writer.writerow([t,t,ref.x,ref.y,ref.theta,ref.x,ref.y,ref.theta,v,t,0,0])
    with (tmp_path/'ground_truth.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['sim_time','x_world','y_world','theta_world','vx_world','vy_world'])
        for t in times:
            ref=curve.sample(float(t));stop=t>=curve.period-1. or (stall and 25.<=t<=25.2)
            slip=.1 if endpoint_slip and t==times[-1] else 0.
            writer.writerow([t,ref.x+slip,ref.y,ref.theta,0. if stop else ref.dx,0. if stop else ref.dy])
    with (tmp_path/'blower.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['start_time','duration','accepted'])
        writer.writerow([8.,curve.period+1.,1])
    monkeypatch.setattr('sta_controller.gazebo_disturbance.report',lambda *args:None)
    result=evaluate_trial(tmp_path)
    assert result['passed'] is expected
    assert result['full_window_force_coverage']
    if stall:assert not result['forward_motion_throughout_force']
    if endpoint_slip:assert result['true_endpoint_error_m']==pytest.approx(.1)
