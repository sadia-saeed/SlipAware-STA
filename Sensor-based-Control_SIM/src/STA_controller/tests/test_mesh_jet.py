"""Geometry, first-hit occlusion and momentum checks for the jet approximation."""
from copy import deepcopy
import math
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest
import yaml

from sta_controller.mesh_jet import audit_model, jet_wrench, validate_jet
from sta_controller.makita_blower import target_force_settings


def settings():
    return yaml.safe_load((Path(__file__).parents[1]/'config/makita_dub184.yaml').read_text())


def test_source_profile_respects_catalogue_speed_without_asserting_target_force():
    out=target_force_settings(settings())
    velocity=validate_jet(out['disturbance']['jet'],10.9)
    assert 40 < velocity < 52.1
    assert out['blower_model']['effective_target_force_n'] is None
    assert not out['blower_model']['hardware_equivalence_validated']
    assert out['blower_model']['force_basis']=='uncalibrated_cad_interception_and_jet_drag'


@pytest.mark.parametrize('change',[{'nozzle_diameter_m':0.}, {'nozzle_diameter_m':.02},
    {'nozzle_diameter_m':.12},
    {'drag_coefficient':-1.}, {'drag_coefficient':2.5}, {'ray_grid':0},
    {'spread_half_angle_deg':float('nan')}, {'aim_height_model_m':float('inf')}])
def test_invalid_or_inconsistent_jet_assumptions_fail_before_running_gazebo(change):
    jet=settings()['blower_model']['jet'];jet.update(change)
    with pytest.raises(ValueError):validate_jet(jet,10.9)


def test_measured_target_load_does_not_get_reduced_by_the_interception_model():
    s=settings();s['blower_model']['measured_target_force_n']=.8
    out=target_force_settings(s)
    assert out['disturbance']['load_model']=='rated_point_force'
    assert out['disturbance']['force']==.8


@pytest.mark.parametrize('heading',[0.,math.pi/2,math.pi,-math.pi/2])
def test_cad_center_of_pressure_gives_the_world_wrench_about_the_real_link_com(heading):
    cp=np.array([.1,0.,.1]);base=np.array([0.,0.,.05])
    rows=[[angle,2.,*cp,2.] for angle in np.arange(0.,2*math.pi,math.pi/2)]
    b=dict(direction=[0.,1.,0.],direction_frame='world',jet=dict(table=rows,base_link_com_model_m=base))
    q=(0.,0.,math.sin(heading/2),math.cos(heading/2))
    wrench=jet_wrench(b,q)
    expected_arm=np.array([.1*math.cos(heading),.1*math.sin(heading),.05])
    assert wrench[:3]==pytest.approx((0.,2.,0.))
    assert wrench[3:]==pytest.approx(np.cross(expected_arm,[0.,2.,0.]))


def test_zero_force_lookup_does_not_invent_a_moment_or_pull_centroid_towards_empty_space():
    b=dict(direction=[0.,1.,0.],direction_frame='body',jet=dict(base_link_com_model_m=[0.,0.,0.],
        table=[[0.,2.,.1,0.,0.,2.],[math.pi,0.,99.,99.,99.,0.]]))
    assert jet_wrench(b,(0.,0.,0.,1.))==pytest.approx((0.,1.,0.,0.,0.,.1))


def test_model_audit_uses_mass_weighted_com_and_parallel_axis_inertia(tmp_path):
    path=tmp_path/'model.sdf'
    inertial='<inertial><mass>1</mass><inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz></inertia></inertial>'
    path.write_text('<sdf><model><link name="a">'+inertial+'</link><link name="b"><pose>2 0 0 0 0 0</pose>'+inertial+'</link></model></sdf>')
    audit=audit_model(path)
    assert audit['mass_kg']==2.
    assert audit['com_model_m']==pytest.approx([1.,0.,0.])
    assert audit['inertia_at_com_kg_m2']==pytest.approx(np.diag([2.,4.,4.]))


@pytest.fixture(scope='module')
def sampler(tmp_path_factory):
    compiler=shutil.which('g++')
    if compiler is None:pytest.skip('CAD preprocessing requires a C++ compiler')
    from sta_controller import mesh_jet
    executable=tmp_path_factory.mktemp('jet_sampler')/'sampler'
    subprocess.run([compiler,'-std=c++17','-O3',str(Path(mesh_jet.__file__).with_name('jet_mesh_sampler.cpp')),
                    '-o',str(executable)],check=True,capture_output=True)
    return executable


def test_first_exposed_surface_intercepts_jet_once_and_respects_momentum_budget(sampler,tmp_path):
    # Two fully covering plates. The rear plate must not double the drag or
    # move the centroid behind the actual first surface.
    triangles=[]
    for x in [0.,.02]:
        triangles.extend([[[x,-.2,-.1],[x,.2,-.1],[x,.2,.3]],
                          [[x,-.2,-.1],[x,.2,.3],[x,-.2,.3]]])
    with (tmp_path/'mesh.bin').open('wb') as stream:
        stream.write(struct.pack('<Q',len(triangles)));stream.write(np.array(triangles,dtype='<f8').tobytes())
    output=tmp_path/'table.csv'
    subprocess.run([str(sampler),str(tmp_path/'mesh.bin'),str(output),'10.9','.04','0.','.1016',
                    '1.2','.1','0.','96','16','0.'],check=True,capture_output=True)
    rows=np.genfromtxt(output,delimiter=',',names=True)
    assert rows['force_n'][0]==pytest.approx(.5*1.2*10.9,rel=.015)
    assert rows['cp_x_m'][0]==pytest.approx(0.,abs=1e-10)
    assert rows['cp_z_m'][0]==pytest.approx(.1,abs=1e-10)
    assert max(rows['intercepted_momentum_n'])<=10.9


@pytest.mark.parametrize('gui,completed,fault,inspected,normal_exit',[
    (True,True,'',False,True), (False,True,'',False,False),
    (True,False,'',True,True), (True,True,'bad sensor',False,False)])
def test_completed_failed_gui_experiment_is_distinct_from_a_process_or_sensor_failure(
        tmp_path,monkeypatch,gui,completed,fault,inspected,normal_exit,capsys):
    from sta_controller import gazebo_disturbance as trial
    config=tmp_path/'config.yaml';config.write_text('{}')
    result=dict(passed=False,controller_completed=completed,controller_fault=fault,
                execution=dict(runner_failure='' if not inspected else 'safety_abort.json',failed_trial_inspected=inspected))
    monkeypatch.setattr(trial,'make_trial',lambda *args: ({},{}))
    monkeypatch.setattr(trial,'execute_trial',lambda *args: None)
    monkeypatch.setattr(trial,'evaluate_trial',lambda *args: result)
    args=['--config',str(config),'--output-directory',str(tmp_path/'run')]
    if gui:args.append('--gui')
    if normal_exit:trial.main(args)
    else:
        with pytest.raises(SystemExit) as stopped:trial.main(args)
        assert stopped.value.code==1
    assert not result['passed']
    assert 'EXPERIMENT RESULT: FAILED' in capsys.readouterr().out
