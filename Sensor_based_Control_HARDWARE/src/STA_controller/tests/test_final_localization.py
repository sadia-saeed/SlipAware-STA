"""Focused fusion contracts; Gazebo experiments exercise the installed EKF."""
from copy import deepcopy
import json
from pathlib import Path
import time
from types import SimpleNamespace
import math

import numpy as np
import pytest
import rclpy
from rclpy.time import Time
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
import yaml
from sta_controller.localization.slip_detector import SlipDetector
from sta_controller.localization.sensor_adapter import SensorAdapter,covariance,scan_quality,require_hardware_health
from sta_controller.localization.lidar_odometry import wrap

ROOT=Path(__file__).resolve().parents[1]
CFG=yaml.safe_load((ROOT/'config/localization.yaml').read_text())


def test_slip_persistence_hysteresis_and_covariance():
    d=SlipDetector(CFG['fusion']);normal=d.wheel_variance()
    for t in (0.,.1,.2,.3):assert not d.update(t,.15,.01,0.)
    assert d.update(.4,.15,.01,0.) and d.wheel_variance()>100*normal
    for t in (.5,.7,.9,1.1):assert d.update(t,.1,.1,0.)
    assert not d.update(1.3,.1,.1,0.) and d.wheel_variance()==normal


@pytest.mark.parametrize('wheel,lidar,rate,reliable',[(.005,-.005,0.,True),(.15,.0,1.2,True),(.15,.0,0.,False)])
def test_no_slip_from_low_motion_rotation_or_bad_lidar(wheel,lidar,rate,reliable):
    d=SlipDetector(CFG['fusion'])
    for t in np.arange(0.,2.,.1):assert not d.update(float(t),wheel,lidar,rate,reliable)


def test_timestamp_gap_does_not_count_as_persistent_slip():
    d=SlipDetector(CFG['fusion']);assert not d.update(0.,.1,-.1,0.)
    assert not d.update(2.,.1,-.1,0.)


@pytest.fixture
def adapter(tmp_path):
    rclpy.init();node=SensorAdapter(deepcopy(CFG),tmp_path)
    node.initialized=True
    now=[1.];node.get_clock=lambda:SimpleNamespace(now=lambda:Time(seconds=now[0]))
    class Recorder:
        def __init__(self):self.messages=[]
        def publish(self,msg):self.messages.append(msg)
    for key in ('wheel_pub','lidar_pub','imu_pub','fused_pub','status_pub'):setattr(node,key,Recorder())
    yield node,now
    node.destroy_node();rclpy.shutdown()


def odom(t=1.):
    m=Odometry();m.header.stamp=Time(seconds=t).to_msg();m.header.frame_id='odom';m.child_frame_id='base_footprint';m.pose.pose.orientation.w=1.;m.pose.covariance=covariance([.001]*6)
    return m


def test_wheel_covariance_switch_preserves_measurement(adapter):
    n,now=adapter;n.anchor=0.;m=odom();m.twist.twist.linear.x=.1;n.wheel(m)
    assert n.wheel_pub.messages[-1].twist.covariance[0]==CFG['fusion']['wheel_stddev']**2
    n.detector.slip=True;now[0]=1.05;m.header.stamp=Time(seconds=1.05).to_msg();n.wheel(m)
    out=n.wheel_pub.messages[-1];assert out.twist.twist.linear.x==.1
    assert out.twist.covariance[0]==CFG['fusion']['wheel_slip_stddev']**2
    assert min(out.twist.covariance[i] for i in range(0,36,7))>0


def healthy_inputs(n):
    for k in ('wheel','imu','lidar','scan'):n.received(k,1.)
    n.quality=1.


def test_guarded_output_frames_and_stale_stop(adapter):
    n,now=adapter;healthy_inputs(n);n.fused(odom())
    assert n.ready and n.fused_pub.messages[-1].child_frame_id=='base_footprint'
    n.detector.slip=True;now[0]=1.4
    for k in ('wheel','imu','ekf'):n.received(k,1.4)
    n.watchdog();assert n.failed and math.isnan(n.fused_pub.messages[-1].pose.pose.position.x)
    n.fused(odom(1.4));assert math.isnan(n.fused_pub.messages[-1].pose.pose.position.x)


def test_wrong_ekf_frame_is_latched_fault(adapter):
    n,now=adapter;healthy_inputs(n);m=odom();m.header.frame_id='map';n.fused(m);assert n.failed


def test_lidar_jump_does_not_refresh_health(adapter):
    n,now=adapter;healthy_inputs(n);n.lidars.append((1.,0.,0.,0.));now[0]=1.1;m=odom(1.1);m.pose.pose.position.x=2.;n.lidar(m)
    assert n.times['lidar']==1. and not n.lidar_pub.messages


def test_scan_geometry_checks():
    m=LaserScan();m.range_min=.12;m.range_max=3.5;m.angle_min=0.;m.angle_increment=2*math.pi/360;m.ranges=[2.]*360
    assert scan_quality(m,CFG['fusion'])>=1.
    m.ranges=[float('inf')]*360;assert scan_quality(m,CFG['fusion'])==0.


def test_ekf_independence_and_tf_contract():
    p=yaml.safe_load((ROOT/'config/ekf_localization.yaml').read_text())['ekf_filter_node']['ros__parameters']
    assert [i for i,v in enumerate(p['odom0_config']) if v]==[6,7]
    assert [i for i,v in enumerate(p['odom1_config']) if v]==[0,1]
    assert [i for i,v in enumerate(p['imu0_config']) if v]==[5,11]
    assert p['two_d_mode'] and not p['publish_tf'] and not p['use_control']


def test_hardware_health_blocks_missing_stale_or_faulted_data():
    node=SimpleNamespace(get_clock=lambda:SimpleNamespace(now=lambda:Time(seconds=1.)))
    with pytest.raises(RuntimeError):require_hardware_health(node)
    node.localization_health={'stamp':1.,'healthy':True,'fault':False};node.localization_health_wall=time.monotonic();require_hardware_health(node)
    node.localization_health['fault']=True
    with pytest.raises(RuntimeError):require_hardware_health(node)


def test_intentional_stop_does_not_create_sensor_fault(adapter):
    n,now=adapter;n.ready=True;(n.output/'inspection_request.json').write_text('{}');now[0]=10.
    n.watchdog();n.wall_watchdog();assert not n.failed

def test_closed_encoder_ignores_further_joints():
    from sta_controller.simulation_interfaces import ActuatorEncoder
    from sensor_msgs.msg import JointState
    ActuatorEncoder.joints(SimpleNamespace(closed=True),JointState())


def test_hardware_cli_retains_arming_and_custom_gains():
    from sta_controller.hardware import parser,parameters
    args=parser().parse_args(['run','--session','unit','--localization-mode','fused','--k11','0.14'])
    p=parameters(args)
    assert p['odom_topic']=='/localization/fused_odom' and p['check_robot_connection']
    assert p['k11']==.14 and not p['use_sim_time'] and not p['timed_disturbance']


def test_invalid_imu_covariance_cannot_refresh_health(adapter):
    from sensor_msgs.msg import Imu
    n,now=adapter;n.anchor=0.;m=Imu();m.header.stamp=Time(seconds=1.).to_msg();m.header.frame_id='base_footprint';m.orientation.w=1.;m.orientation_covariance[8]=float('nan');n.imu(m)
    assert 'imu' not in n.times and not n.imu_pub.messages

def test_lidar_imu_angular_inconsistency_is_rejected(adapter):
    n,now=adapter;healthy_inputs(n);n.lidars.append((1.,0.,0.,0.));now[0]=1.1;m=odom(1.1);m.pose.pose.orientation.z=math.sin(.1/2);m.pose.pose.orientation.w=math.cos(.1/2);n.lidar(m)
    assert n.times['lidar']==1. and not n.lidar_pub.messages


def test_imu_covariance_rotates_with_measured_mount(adapter):
    from sensor_msgs.msg import Imu
    from geometry_msgs.msg import Quaternion
    n,now=adapter;n.anchor=0.;q=Quaternion(x=math.sin(math.pi/4),w=math.cos(math.pi/4))
    n.buffer.lookup_transform=lambda *args:SimpleNamespace(transform=SimpleNamespace(rotation=q))
    m=Imu();m.header.stamp=Time(seconds=1.).to_msg();m.header.frame_id='imu_link';m.orientation.w=1.;m.angular_velocity.y=.1
    m.orientation_covariance=[.01,0.,0.,0.,.04,0.,0.,0.,.09];m.angular_velocity_covariance=list(m.orientation_covariance);n.imu(m)
    out=n.imu_pub.messages[-1]
    assert abs(out.angular_velocity.z-.1)<1e-10
    assert abs(out.angular_velocity_covariance[8]-.04)<1e-10


def test_rolling_constraint_relaxes_on_lateral_slip():
    d=SlipDetector(CFG['fusion'])
    for t in (0.,.1,.2,.3,.4):d.update(t,.1,.1,0.,lateral_v=.12)
    assert d.slip


def test_driver_covariance_is_respected_and_lateral_constraint_relaxes(adapter):
    n,now=adapter;n.anchor=0.;m=odom();m.twist.covariance[0]=.01;n.wheel(m)
    assert n.wheel_pub.messages[-1].twist.covariance[0]==.01
    assert n.wheel_pub.messages[-1].twist.covariance[7]==CFG['fusion']['lateral_stddev']**2
    n.detector.slip=True;now[0]=1.05;m.header.stamp=Time(seconds=1.05).to_msg();n.wheel(m)
    assert n.wheel_pub.messages[-1].twist.covariance[7]==CFG['fusion']['wheel_slip_stddev']**2


def test_bad_driver_covariance_does_not_refresh_health(adapter):
    n,now=adapter;n.anchor=0.;m=odom();m.twist.covariance[0]=float('nan');n.wheel(m)
    assert 'wheel' not in n.times


def test_reference_is_a_white_dashed_line_marker():
    from nav_msgs.msg import Path as RosPath
    from geometry_msgs.msg import PoseStamped
    from sta_controller.localization.localization_compare import reference_marker
    path=RosPath();path.header.frame_id='odom'
    for x in np.linspace(0,1,101):
        p=PoseStamped();p.pose.position.x=float(x);path.poses.append(p)
    m=reference_marker(path)
    assert m.type==m.LINE_LIST and 0<len(m.points)<200
    assert m.color.r==m.color.g==m.color.b==m.color.a==1.


def test_csv_units_columns_errors_and_separate_status(tmp_path):
    import csv
    from sta_controller.localization.localization_compare import export
    p=tmp_path;meta={'localization':{'mode':'fused','rf2o':{},'settings':CFG,'full_trajectory':True},
        'duration':1.,'gains':{'k11':.12,'k12':.01,'k21':.4,'k22':.03},
        'controller_parameters':{'odom_topic':'/localization/fused_odom'},
        'physical':{'blower':{'enabled':False,'start':2.,'duration':10.,'force':3.2}}}
    (p/'scenario.json').write_text(json.dumps(meta));(p/'encoder_origin.json').write_text('{"sim_time":0.0}')
    (p/'sta_test.status.json').write_text(json.dumps({'completed':True,'phase':'complete','reference_elapsed':1.,'zero_command_sent':True}))
    data={}
    for key,offset,velocity in [('wheel',0.,.11),('lidar',.01,.12),('fused',.005,.13),('truth',0.,.10),('reference',0.,.14)]:
        data[key]=[(float(t),float(.1*t+offset),0.,0.,velocity,0.,0.) for t in np.linspace(0,3,31)]
    data['scan']=[(float(t),360,360) for t in np.linspace(0,3,31)];data['command']=[]
    metrics=export(p,data,1.,'',{})
    with (p/'localization.csv').open() as f:
        raw=list(csv.reader(f));assert all(len(row)==len(raw[0]) for row in raw)
    with (p/'localization.csv').open() as f:row=next(csv.DictReader(f))
    assert abs(float(row['wheel_v'])-.11)<1e-12 and abs(float(row['lidar_v'])-.12)<1e-12
    assert abs(float(row['truth_v'])-.10)<1e-12 and abs(float(row['fused_v'])-.13)<1e-12
    assert abs(float(row['fused_error_m'])-.005)<1e-12
    assert abs(metrics['overall']['fused_localization_rmse_m']-.005)<1e-12
    assert all((p/n).exists() for n in ('trajectory_comparison.png','tracking.csv','localization.csv','tracking_metrics.json','localization_metrics.json','experiment_status.json'))
    status=json.loads((p/'experiment_status.json').read_text());assert status['reference_completed'] and not status['sustained_recovery']


def test_initial_pose_is_acknowledged_once_and_never_resets_tracking(adapter):
    n,now=adapter;n.initialized=False;n.initial_pose=odom();n.anchor=0.;calls=[]
    future=SimpleNamespace(done=lambda:True,exception=lambda:None,result=lambda:object())
    def request(req):calls.append(req);return future
    n.initial_client=SimpleNamespace(service_is_ready=lambda:True,call_async=request)
    n.initialize_pose();assert not n.initialized
    n.initialize_pose();assert n.initialized and len(calls)==1
    for i in range(10):n.initialize_pose()
    assert len(calls)==1 and (n.output/'ekf_initial_pose.json').exists()

def test_invalid_initial_wheel_position_cannot_initialize_ekf(adapter):
    n,now=adapter;m=odom();m.pose.pose.position.x=float('nan');n.wheel(m)
    assert n.initial_pose is None and n.anchor is None


def test_native_calibration_remains_separate_from_fused_tracking():
    from sta_controller.hardware import parser,parameters
    assert parameters(parser().parse_args(['calibrate','--session','cal']))['odom_topic']=='/odom'
    assert parameters(parser().parse_args(['check','--session','check']))['odom_topic']=='/localization/fused_odom'


@pytest.mark.parametrize('lead,accepted', [(0.03, True), (0.06, False)])
def test_hardware_readiness_uses_configured_clock_tolerance(lead, accepted):
    from sta_controller.hardware import HardwareController
    node = SimpleNamespace(
        done=False, stop_requested=False, pose=(0., 0., 0.),
        odom_wall=time.monotonic(), odom_stamp=1. + lead,
        measured=(0., 0.), valid_samples=5, motion_enabled=False,
        get_parameter=lambda key: SimpleNamespace(value=False),
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=1.)),
        message_class=type('Twist', (), {}),
        p={'odom_future_tolerance': .05, 'odom_timeout': .25,
           'wall_timeout': .5, 'check_robot_connection': False})
    if accepted:
        assert HardwareController.live_checks(node, stationary=True)['motion_enabled'] is False
    else:
        with pytest.raises(RuntimeError, match='Stale/future'):
            HardwareController.live_checks(node, stationary=True)


def test_five_hz_hardware_lidar_allows_one_missing_scan_then_stops(adapter):
    n, now = adapter
    n.f['lidar_timeout'] = CFG['hardware']['lidar_timeout']
    healthy_inputs(n)
    n.ready = True
    now[0] = 1.4
    for key in ('wheel', 'imu', 'ekf'):
        n.received(key, now[0])
    n.watchdog()
    assert n.healthy() and not n.failed
    now[0] = 1.51
    for key in ('wheel', 'imu', 'ekf'):
        n.received(key, now[0])
    n.watchdog()
    assert n.failed


def test_lidar_turn_validation_uses_matching_imu_interval(adapter):
    n, now = adapter
    healthy_inputs(n)
    now[0] = 1.2
    n.received('scan', 1.2)
    n.received('imu', 1.2)
    n.lidars.append((1., 0., 0., 0.))
    n.gyro = 3.
    n.gyros.extend([(0.9, 0.), (1., 0.), (1.1, 1.5), (1.2, 3.)])
    msg = odom(1.2)
    msg.pose.pose.orientation.z = math.sin(.3 / 2)
    msg.pose.pose.orientation.w = math.cos(.3 / 2)
    n.lidar(msg)
    assert n.times['lidar'] == 1.2 and n.lidar_pub.messages


def test_imu_interval_average_does_not_hide_real_disagreement(adapter):
    n, now = adapter
    healthy_inputs(n)
    now[0] = 1.2
    n.received('scan', 1.2)
    n.received('imu', 1.2)
    n.lidars.append((1., 0., 0., 0.))
    n.gyros.extend([(1., 0.), (1.1, 0.), (1.2, 0.)])
    msg = odom(1.2)
    msg.pose.pose.orientation.z = math.sin(.3 / 2)
    msg.pose.pose.orientation.w = math.cos(.3 / 2)
    n.lidar(msg)
    assert n.times['lidar'] == 1. and not n.lidar_pub.messages
    assert 'angular disagreement' in (n.output / 'lidar_rejections.csv').read_text()


def test_gyro_average_rejects_missing_or_invalid_history():
    from sta_controller.localization.sensor_adapter import mean_angular_rate
    assert mean_angular_rate([(1., 0.), (1.1, 1.), (1.2, 2.)], 1., 1.2) == pytest.approx(1.)
    assert mean_angular_rate([(1., 0.), (1.2, 2.)], 1., 1.2) is None
    assert mean_angular_rate([(1.1, 0.), (1.2, 2.)], 1., 1.2) is None
    assert mean_angular_rate([(1., float('nan')), (1.1, 2.)], 1., 1.1) is None


def test_fault_status_keeps_original_reason(adapter):
    n, now = adapter
    n.fail('recorded sensor failure')
    n.publish_status()
    assert json.loads(n.status_pub.messages[-1].data)['reason'] == 'recorded sensor failure'


def test_nominal_hardware_profile_preserves_full_geometry_and_gains():
    from sta_controller.trajectory import FigureEight
    from sta_controller.hardware import parser, parameters
    from sta_controller.turtlebot3_controller import TurtleBotController
    args = parser().parse_args(['run', '--session', 'profile', '--config', str(ROOT/'config/controller_hardware_nominal.yaml')])
    p = parameters(args)
    curve = FigureEight(p['trajectory_amplitude_x'], p['trajectory_amplitude_y'], p['trajectory_frequency'])
    assert curve.period == pytest.approx(78.5398163397)
    assert p['experiment_duration'] == 0.
    assert [p[k] for k in ('k11', 'k12', 'k21', 'k22')] == [.12, .01, .4, .03]
    assert p['odom_topic'] == '/localization/fused_odom'
    logger = SimpleNamespace(info=lambda text: None)
    node = SimpleNamespace(p=p, trajectory=curve, duration=curve.period, recovery=None, get_logger=lambda:logger)
    TurtleBotController._validate_parameters(node)
    TurtleBotController._check_reference_limits(node)


def test_duplicate_localization_start_is_blocked():
    from rclpy.node import Node
    from sta_controller.localization.sensor_adapter import require_no_localization_publishers
    rclpy.init()
    node = Node('existing_localization_test')
    publisher = node.create_publisher(Odometry, '/localization/fused_odom', 10)
    try:
        with pytest.raises(RuntimeError, match='already running'):
            require_no_localization_publishers(discovery_seconds=1.5)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_startup_guard_does_not_require_a_default_ros_context():
    import subprocess, sys
    result = subprocess.run([sys.executable, '-c',
        'from sta_controller.localization.sensor_adapter import require_no_localization_publishers; require_no_localization_publishers(.1)'],
        capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr


def test_hardware_coverage_override_keeps_simulation_and_geometry_checks():
    from sta_controller.localization.sensor_adapter import hardware_configuration
    cfg = hardware_configuration(CFG)
    assert cfg['fusion']['min_scan_fraction'] == .25
    assert CFG['fusion']['min_scan_fraction'] == .3
    msg = LaserScan()
    msg.range_min = .12
    msg.range_max = 3.5
    msg.angle_min = 0.
    msg.angle_increment = 2*math.pi/360
    msg.ranges = [2. if i%18<5 else float('inf') for i in range(360)]
    assert scan_quality(msg, CFG['fusion']) == 0.
    assert scan_quality(msg, cfg['fusion']) == 1.
    msg.ranges = [2. if i%18<4 else float('inf') for i in range(360)]
    assert scan_quality(msg, cfg['fusion']) == 0.
    # Plenty of beams on a short straight wall still lack planar observability.
    msg.angle_min = -.2
    msg.angle_increment = .4/360
    msg.ranges = [1./math.cos(msg.angle_min+i*msg.angle_increment) for i in range(360)]
    assert scan_quality(msg, cfg['fusion']) < 1.


def test_unready_localization_explains_low_beam_coverage(adapter):
    n, now = adapter
    msg = LaserScan()
    msg.header.stamp = Time(seconds=1.).to_msg()
    msg.range_min = .12
    msg.range_max = 3.5
    msg.angle_min = 0.
    msg.angle_increment = 2*math.pi/360
    msg.ranges = [2. if i%18<5 else float('inf') for i in range(360)]
    n.scan(msg)
    n.publish_status()
    data = json.loads(n.status_pub.messages[-1].data)
    assert not data['healthy'] and not data['fault']
    assert '100/360' in data['reason'] and '30%' in data['reason']
