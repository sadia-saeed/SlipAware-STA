from copy import deepcopy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from sta_controller.simulation_model import (Actuator, Encoder, blower_wrench, read_config,
                                            randomized_scenario, generate_model, cylinder_inertia)
from sta_controller.experiments import scenario_cost, rms, align_truth


@pytest.fixture
def config():
    return read_config(Path(__file__).resolve().parents[1])


def test_randomization_is_seeded_and_validation_disjoint(config):
    a, b = randomized_scenario(config, 2100), randomized_scenario(config, 2100)
    assert a == b
    assert a != randomized_scenario(config, 2101)
    assert not set(range(2100, 2108)) & set(config['optimization']['validation_seeds'])
    for key, specification in config['robot_uncertainty'].items():
        assert specification['range'][0] <= a['physical'][key] <= specification['range'][1]


def test_actuator_latency_and_analytic_step(config):
    p = deepcopy(config['nominal']); p.update(motor_tau_v=0.1, command_latency=0.05)
    a = Actuator(p); a.push(0, 0.1, 0)
    assert a.update(0.04, 0.01) == (0, 0)
    result = a.update(0.05, 0.01)
    assert result[0] == pytest.approx(0.1*(1-math.exp(-0.1)))
    assert result[1] == 0
    assert a.output[0] > 0


def test_calibration_mapping_and_wheel_cap(config):
    p = deepcopy(config['nominal']); p.update(radius_scale=1.03, separation_scale=1.05,
                                            motor_tau_v=0, motor_tau_w=0, command_latency=0)
    a = Actuator(p); a.push(0, 0.05, 0.2)
    v, w = a.update(.01,.01)
    assert v == pytest.approx(.05*1.03)
    assert w == pytest.approx(.2*1.03/1.05)
    a.push(.01, 20, 50); v, w = a.update(.02,.01)
    assert abs(v)+.5*.16*1.05*abs(w) <= .22*1.03+1e-12


def test_encoder_known_straight_and_turn(config):
    e = Encoder(config['nominal'], 5)
    e.update(0, 0, 0)
    angle = 2*math.pi
    pose, velocity = e.update(1, angle, angle)
    assert pose == pytest.approx((.033*angle, 0, 0))
    assert velocity == pytest.approx((.033*angle, 0))
    pose, velocity = e.update(2, 0, 2*angle)
    assert pose[:2] == pytest.approx((.033*angle, 0))
    assert pose[2] == pytest.approx(2*.033*angle/.16)
    with pytest.raises(ValueError): e.update(2,0,0)


def test_encoder_noise_reproducible_and_no_truth_input(config):
    p=deepcopy(config['nominal']); p['encoder_increment_noise']=.001
    a,b,c=Encoder(p,7),Encoder(p,7),Encoder(p,8)
    for i in range(20):
        out=a.update(i*.01,i*.02,i*.021)
        assert out == b.update(i*.01,i*.02,i*.021)
        different=c.update(i*.01,i*.02,i*.021)
    assert out != different


def test_imu_heading_wrap_zero_origin_and_native_midpoint(config):
    p=deepcopy(config['nominal']);p.update(odometry_mode='wheel_imu')
    e=Encoder(p,5)
    assert e.update(1,0,0,math.pi-.01)[0] == (0,0,0)
    pose,velocity=e.update(2,2*math.pi,2*math.pi,-math.pi+.01)
    distance=.033*2*math.pi
    assert pose==pytest.approx((distance*math.cos(.01),distance*math.sin(.01),.02))
    assert velocity==pytest.approx((distance,.02))
    with pytest.raises(ValueError):e.update(3,0,0)


def test_imu_mode_validation_and_no_fallback(config):
    p=deepcopy(config['nominal']);p['odometry_mode']='truth'
    with pytest.raises(ValueError):Encoder(p,0)
    p['odometry_mode']='wheel_imu';e=Encoder(p,0)
    with pytest.raises(ValueError):e.update(0,0,0,float('nan'))


def test_ahrs_bias_drift_and_gyro_bias_are_distinct(config):
    from sta_controller.simulation_model import ImuMeasurements
    p=deepcopy(config['nominal']);p.update(imu_yaw_noise=0,imu_yaw_bias=.1,
        imu_yaw_drift_rate=.001,imu_gyro_bias=.002)
    imu=ImuMeasurements(p,5)
    assert imu.measure(2,.4,.3)==pytest.approx((.5,.302,False))
    assert imu.measure(12,.4,.3)==pytest.approx((.51,.302,False))
    # The native relative-yaw estimator cancels an absolute offset at zero.
    p['odometry_mode']='wheel_imu';e=Encoder(p,5)
    e.update(2,0,0,.5)
    assert e.update(12,0,0,.51)[0][2]==pytest.approx(.01)


def test_correlated_ahrs_error_and_loss_reproducible(config):
    from sta_controller.simulation_model import ImuMeasurements
    import numpy as np
    p=deepcopy(config['nominal']);p.update(imu_noise_tau=.2,imu_drop_probability=.03,
        imu_dropout_start=2,imu_dropout_duration=.1)
    a,b=ImuMeasurements(p,4),ImuMeasurements(p,4)
    measured=[];dropped=[]
    for i in range(4000):
        x=a.measure(i*.005,0,0)
        assert x==b.measure(i*.005,0,0)
        measured.append(x[0]);dropped.append(x[2])
    assert all(dropped[400:420]) and 20<sum(dropped)<250
    assert np.corrcoef(measured[:-1],measured[1:])[0,1]>.9
    assert .002<np.std(measured)<.004


def test_invalid_imu_model_parameters(config):
    from sta_controller.simulation_model import ImuMeasurements
    for change in ({'imu_latency':-1},{'imu_drop_probability':1.1},{'imu_yaw_bias':float('nan')}):
        p=deepcopy(config['nominal']);p.update(change)
        with pytest.raises(ValueError):ImuMeasurements(p,0)


def test_direct_solver_and_real_imu_sensor_generation(config,tmp_path):
    from sta_controller.simulation_model import generate_world
    from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
    try:original=Path(get_package_share_directory('turtlebot3_gazebo'))
    except PackageNotFoundError:pytest.skip('Optional TurtleBot3 Gazebo assets are not installed')
    p=deepcopy(config['nominal']);p['imu_enabled']=True
    generate_model(original/'models/turtlebot3_burger/model.sdf',tmp_path/'model.sdf',p)
    model=ET.parse(tmp_path/'model.sdf').getroot()
    sensor=model.find("model/link[@name='imu_link']/sensor")
    assert sensor.get('type')=='imu'
    assert sensor.findtext('plugin/ros/remapping')=='~/out:=/imu'
    generate_world(original/'worlds/empty_world.world',tmp_path/'world.world',2,solver_type='world')
    assert ET.parse(tmp_path/'world.world').findtext('world/physics/ode/solver/type')=='world'


@pytest.mark.parametrize('heading',[0,math.pi/2,math.pi,-math.pi/2])
def test_blower_world_direction_and_offset(config,heading):
    b=deepcopy(config['nominal']['blower']); b.update(enabled=True,force=2,
        direction=[0,1,0],start=1,duration=2,offset_from_com=[.1,0,.03])
    wrench=blower_wrench(b,(0,0,0),(0,0,math.sin(heading/2),math.cos(heading/2)),1.5)
    assert wrench[:3] == pytest.approx((0,2,0))
    assert wrench[3] == pytest.approx(-.06)
    assert wrench[5] == pytest.approx(.2*math.cos(heading))
    assert blower_wrench(b,(0,0,0),(0,0,0,1),.5) == (0,)*6
    b['enabled']=False
    assert blower_wrench(b,(0,0,0),(0,0,0,1),1.5) == (0,)*6


def test_spatial_blower_region_and_decay(config):
    b=deepcopy(config['nominal']['blower']);b.update(enabled=True,force=2,
        position=[0,0,0],start=0,duration=2,activation_mode='spatial_region',
        influence_radius=3,distance_exponent=2)
    assert blower_wrench(b,(4,0,0),(0,0,0,1),1)==(0,)*6
    assert blower_wrench(b,(2,0,0),(0,0,0,1),1)[1]==pytest.approx(.5)


def test_independent_sustained_yaw_torque_is_a_wrench_without_pose_injection(config):
    b=deepcopy(config['nominal']['blower'])
    b.update(enabled=True, force=0., torque=[0., 0., .08], start=8., duration=32.)
    assert blower_wrench(b,(0,0,0),(0,0,0,1),7.99)==(0.,)*6
    for elapsed in (8., 12., 30., 39.99):
        assert blower_wrench(b,(0,0,0),(0,0,0,1),elapsed)==pytest.approx((0.,0.,0.,0.,0.,.08))
    assert blower_wrench(b,(0,0,0),(0,0,0,1),40.)==(0.,)*6


def test_stronger_gust_has_fixed_timing_and_keeps_the_steady_torque_afterwards(config):
    b=deepcopy(config['nominal']['blower'])
    b.update(enabled=True, force=0., torque=[0.,0.,.3], start=8., duration=32.,
             boost_torque=[0.,0.,.25], boost_duration=.35)
    for elapsed in (8., 8.2, 8.34):
        assert blower_wrench(b,(0,0,0),(0,0,0,1),elapsed)[5]==pytest.approx(.55)
    for elapsed in (8.35, 12., 25., 39.99):
        assert blower_wrench(b,(0,0,0),(0,0,0,1),elapsed)[5]==pytest.approx(.3)
    assert blower_wrench(b,(0,0,0),(0,0,0,1),40.)==(0.,)*6


def test_generated_physical_geometry_and_plugin_are_consistent(config,tmp_path):
    from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
    try:original=Path(get_package_share_directory('turtlebot3_gazebo'))/'models/turtlebot3_burger/model.sdf'
    except PackageNotFoundError:pytest.skip('Optional TurtleBot3 Gazebo assets are not installed')
    before=original.read_bytes()
    p=deepcopy(config['nominal']);p.update(radius_scale=1.03,separation_scale=.95,mass_scale=1.15)
    dest=tmp_path/'model.sdf';generate_model(original,dest,p)
    root=ET.parse(dest).getroot().find('model')
    drive=root.find("plugin[@name='turtlebot3_diff_drive']")
    assert float(drive.findtext('wheel_diameter')) == pytest.approx(.066*1.03)
    assert float(drive.findtext('wheel_separation')) == pytest.approx(.16*.95)
    assert drive.findtext('publish_odom') == 'false'
    assert drive.findtext('ros/remapping') == 'cmd_vel:=/sim/drive_cmd'
    for side,mult in [('left',1),('right',-1)]:
        wheel=root.find(f"link[@name='wheel_{side}_link']")
        assert float(wheel.findtext('collision/geometry/cylinder/radius')) == pytest.approx(.033*1.03)
        assert float(wheel.findtext('collision/pose').split()[1]) == pytest.approx(mult*.08*.95)
        assert float(root.findtext(f"joint[@name='wheel_{side}_joint']/pose").split()[1]) == pytest.approx(mult*.08*.95)
        assert float(wheel.findtext('collision/surface/friction/ode/mu')) == .8
        assert float(wheel.findtext('visual/pose').split()[3]) == 0.
        assert [float(v) for v in wheel.findtext('visual/geometry/mesh/scale').split()] == pytest.approx([.001*1.03,.001,.001*1.03])
    assert original.read_bytes()==before
    for inertial in root.findall('link/inertial'):
        assert float(inertial.findtext('mass'))>0
        values=[float(inertial.findtext('inertia/'+k)) for k in ('ixx','iyy','izz')]
        assert min(values)>0 and 2*max(values)<=sum(values)+1e-12


def test_metric_normalization_and_failed_run_penalty(config):
    assert scenario_cost({'true_position_rmse':0,'true_heading_rmse':0,'result':'completed'},config)==0
    assert scenario_cost({'result':'failed'},config)>=100
    assert rms([1,1,1],[0,1,3])==pytest.approx(1)


def test_rigid_truth_alignment_separate_from_estimator():
    import numpy as np
    truth=np.array([(0,2.,3.,math.pi/2),(1,2.,4.,math.pi/2)],
                   dtype=[('sim_time',float),('x_world',float),('y_world',float),('theta_world',float)])
    x,y,t,origin=align_truth(truth,0,np.array([0,1]))
    assert x==pytest.approx([0,1]);assert y==pytest.approx([0,0],abs=1e-12)
    assert t==pytest.approx([0,0]);assert origin==pytest.approx([2,3,math.pi/2])
