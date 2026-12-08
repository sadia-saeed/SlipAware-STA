from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from sta_controller.makita_blower import override_load_case,target_force_settings
from sta_controller.gazebo_disturbance import make_trial
from sta_controller.slip_diagnostics import classify,force_at
from sta_controller.simulation_model import blower_wrench


LIMITS=dict(wheel_speed_threshold=.03,true_speed_threshold=.01,min_duration=.5,speed_deficit_threshold=.03)


def settings():
    return yaml.safe_load((Path(__file__).parents[1]/'config/makita_dub184_hardware_match.yaml').read_text())


def test_12n_is_explicit_stress_force_not_capped_or_mesh_jet():
    original=settings();backup=deepcopy(original)
    selected=override_load_case(original,force_n=12,force_start=12,force_duration=5,
        direction='-x',frame='body',application='com',controller_mode='sta')
    _,trial=make_trial(selected,assets_directory='/tmp/assets-resolved-later')
    force=trial['physical']['blower']
    assert force['force']==12 and force['load_model']=='prescribed_point_force'
    assert force['offset_from_com']==[0,0,0] and force['start']==12 and force['duration']==5
    assert not force['continuous_until_finish']
    assert trial['blower_model']['force_basis']=='numerical_prescribed_stress_load'
    assert not trial['controller_overrides']['rejoin_on_pose_deviation']
    assert original==backup
    _,baseline=make_trial(selected,baseline=True,assets_directory='/tmp/assets-resolved-later')
    assert not baseline['physical']['blower']['enabled']
    assert baseline['controller_overrides']==trial['controller_overrides']
    a=deepcopy(baseline['physical']);a['blower']['enabled']=True
    assert a==trial['physical']


@pytest.mark.parametrize('bad',[dict(force_n=-1),dict(force_n=float('nan')),dict(force_n=float('inf')),
    dict(force_start=-1),dict(force_duration=0),dict(force_duration=-1),dict(force_n=12,fraction=.5)])
def test_invalid_or_conflicting_force_override_rejected(bad):
    with pytest.raises(ValueError):override_load_case(settings(),**bad)


def test_force_window_validation_and_original_mesh_defaults_preserved():
    with pytest.raises(ValueError):
        make_trial(override_load_case(settings(),force_n=12,force_start=47,force_duration=5),assets_directory='/tmp/assets')
    assert target_force_settings(settings())['disturbance']['load_model']=='mesh_jet'
    selected=override_load_case(settings(),force_n=12,force_start=12,force_duration=5,application='com')
    _,trial=make_trial(selected,assets_directory='/tmp/assets')
    force=trial['physical']['blower']
    from math import sqrt
    q=(0,0,sqrt(.5),sqrt(.5))
    force['direction_frame']='world';world=blower_wrench(force,(0,0,0),q,13)
    force['direction_frame']='body';body=blower_wrench(force,(0,0,0),q,13)
    assert world[:3]==pytest.approx([-12,0,0],abs=1e-10)
    assert body[:3]==pytest.approx([0,-12,0],abs=1e-10)
    assert body[3:]==pytest.approx([0,0,0])
    assert blower_wrench(force,(0,0,0),q,17)==(0,)*6


def test_sustained_spin_excludes_transients_and_backdrive_is_not_stationary():
    t=np.arange(0,2,.02);wheel=np.full_like(t,.1)
    v=np.where(t<.2,0,.1)
    stall,mismatch,se,me=classify(t,wheel,v,np.abs(v),LIMITS)
    assert not se and not me
    stall,mismatch,se,me=classify(t,wheel,np.zeros_like(t),np.zeros_like(t),LIMITS)
    assert se and me and np.all(stall)
    stall,mismatch,se,me=classify(t,wheel,np.full_like(t,-.1),np.full_like(t,.1),LIMITS)
    assert not se and me and not np.any(stall)
    # Lateral travel is not a stationary body, even if its forward speed is zero.
    assert not classify(t,wheel,np.zeros_like(t),np.full_like(t,.1),LIMITS)[2]


def test_packet_gaps_do_not_form_a_fictitious_sustained_interval():
    t=np.array([0,.05,.1,.15,1,1.05,1.1,1.15])
    assert not classify(t,np.ones(8)*.1,np.zeros(8),np.zeros(8),LIMITS)[2]


def test_accepted_wrench_coverage_ends_at_acknowledged_clear(tmp_path):
    with (tmp_path/'blower.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['request_time','start_time','duration','fx_world','fy_world','fz_world','tx_world','ty_world','tz_world','accepted'])
        w.writerow([12,12.002,5,-12,0,0,0,0,0,1])
    (tmp_path/'blower_events.jsonl').write_text(json.dumps({'event':'clear_completed','sim_time':16.,'success':True})+'\n')
    force=force_at(np.array([12,12.01,15.9,16.,17.]),tmp_path)
    assert force[:,0]==pytest.approx([0,-12,-12,0,0])


def test_clear_callback_accepts_actual_empty_link_request_response(tmp_path):
    from concurrent.futures import Future
    from types import SimpleNamespace
    from gazebo_msgs.srv import LinkRequest
    from sta_controller.simulation_interfaces import TruthAndBlower
    future=Future();future.set_result(LinkRequest.Response())
    events=[];messages=[];cleared=[]
    node=object.__new__(TruthAndBlower)
    node.output_dir=tmp_path;node.clear=SimpleNamespace(call_async=lambda request:future)
    node.force_reported_on=True
    node.slip_observer=SimpleNamespace(confirmed_clear=lambda:cleared.append(True))
    node.force_event=lambda event,**kwargs:events.append((event,kwargs))
    node.get_logger=lambda:SimpleNamespace(info=messages.append)
    result=node.request_force_clear('scheduled_end')
    assert result is future and events[-1][1]['success']
    assert messages and 'BLOWER OFF' in messages[-1] and cleared and not node.force_reported_on


def test_normal_gui_retention_waits_after_safe_completion(monkeypatch,tmp_path):
    import sta_controller.gazebo_disturbance as module
    from types import SimpleNamespace
    class Socket:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def settimeout(self,*args):pass
        def connect_ex(self,*args):return 111
    class Process:
        def __init__(self):self.polls=0
        def poll(self):
            self.polls+=1
            return 0 if self.polls>=7 else None
        returncode=0
    process=Process();evaluated=[]
    def prepare(definition,directory,config):
        directory.mkdir()
        (directory/'sta_test.status.json').write_text('{"completed":true}')
        (directory/'inspection_ready.json').write_text('{"force_clear_confirmed":true}')
        return {'physical':{'blower':{}}}
    monkeypatch.setattr(module,'isolated_environment',lambda config:dict(ROS_DOMAIN_ID='87',ROS_LOCALHOST_ONLY='1',GAZEBO_MASTER_URI='http://127.0.0.1:11387'))
    monkeypatch.setattr(module,'prepare_run',prepare)
    monkeypatch.setattr(module.socket,'socket',Socket)
    monkeypatch.setattr(module.subprocess,'Popen',lambda *a,**k:process)
    monkeypatch.setattr(module.time,'sleep',lambda delay:None)
    monkeypatch.setattr(module,'stop_process',lambda p:None)
    monkeypatch.setattr(module,'evaluate_trial',lambda directory:evaluated.append(process.polls))
    module.execute_trial({'duration':48},tmp_path/'run',{'simulation':{'gazebo_port':11387}},gui=True)
    assert evaluated and evaluated[0]<process.polls
    assert (tmp_path/'run/inspection_request.json').exists()


@pytest.mark.skipif(__import__('os').environ.get('STA_SLIP_ROS_TESTS')!='1',reason='Isolated mock service test')
def test_real_humble_clear_rpc_empty_ack_does_not_crash(tmp_path):
    import time
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import SingleThreadedExecutor
    from gazebo_msgs.srv import LinkRequest
    from types import SimpleNamespace
    from sta_controller.simulation_interfaces import TruthAndBlower
    rclpy.init();node=Node('slip_clear_protocol_test');executor=SingleThreadedExecutor();executor.add_node(node)
    service=node.create_service(LinkRequest,'/slip_test/clear',lambda request,response:response)
    client=node.create_client(LinkRequest,'/slip_test/clear');events=[]
    fake=SimpleNamespace(clear=client,force_event=lambda event,**kwargs:events.append((event,kwargs)),
        force_reported_on=True,slip_observer=None,get_logger=node.get_logger,output_dir=tmp_path)
    try:
        assert client.wait_for_service(timeout_sec=2)
        future=TruthAndBlower.request_force_clear(fake,'scheduled_end')
        deadline=time.monotonic()+3
        while time.monotonic()<deadline and (not future.done() or len(events)<2):executor.spin_once(timeout_sec=.02)
        assert future.done() and future.result() is not None
        assert events[-1][1]['success'] and not fake.force_reported_on
    finally:executor.shutdown();node.destroy_node();rclpy.shutdown()


@pytest.mark.parametrize('start,continuous,expected',[(12.002,False,.15),(16.95,False,.05),(17.,False,0.),(18.,True,.15)])
def test_finite_wrench_jobs_cannot_extend_past_the_end(start,continuous,expected):
    from sta_controller.simulation_interfaces import bounded_wrench_hold
    assert bounded_wrench_hold(start,0,dict(start=12,duration=5,continuous_until_finish=continuous),.15)==pytest.approx(expected)
