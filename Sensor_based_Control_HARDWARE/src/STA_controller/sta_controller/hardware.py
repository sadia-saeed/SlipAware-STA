"""Supervised native-odometry hardware operations; no simulator imports or auto-arming."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.qos import qos_check_compatible, QoSCompatibility

from .super_twisting import limit_command
from .turtlebot3_controller import TurtleBotController, DEFAULTS, SIGNED_PARAMETERS


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    operations = cli.add_subparsers(dest='operation', required=True)
    for operation in ('check', 'calibrate', 'run', 'export'):
        p = operations.add_parser(operation)
        p.add_argument('--session', required=True)
        p.add_argument('--results-root', type=Path, default=Path.cwd()/'hardware_results')
        if operation != 'export':
            p.add_argument('--config', type=Path)
            p.add_argument('--localization-mode',choices=['wheel_imu'] if operation=='calibrate' else ['fused'],default='wheel_imu' if operation=='calibrate' else 'fused')
            for key in ('odom-topic','cmd-vel-topic','odom-frame','base-frame','command-type'):
                p.add_argument('--'+key)
        if operation == 'run':
            p.add_argument('--duration', type=float)
            for key in ('k11','k12','k21','k22'):
                p.add_argument('--'+key, type=float)
    return cli


def session_path(args):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', args.session):
        raise ValueError('Use a session name containing letters, digits, dot, dash or underscore')
    root=args.results_root.expanduser().resolve()
    path=root/args.session
    if path.resolve().parent!=root or path.is_symlink():raise ValueError('Session must be a direct, nonsymlink child of results root')
    return path


def parameters(args):
    config = args.config or Path(get_package_share_directory('sta_controller'))/'config/controller_hardware.yaml'
    p = yaml.safe_load(config.read_text())['sta_controller']['ros__parameters']
    if p.get('use_sim_time') is not False:
        raise ValueError('Hardware configuration requires use_sim_time: false')
    unknown = set(p)-set(DEFAULTS)-{'use_sim_time'}
    if unknown:
        raise ValueError(f'Unknown hardware parameters: {sorted(unknown)}')
    p = {**DEFAULTS, **p}
    for key in ('odom_topic','cmd_vel_topic','odom_frame','base_frame','command_type','k11','k12','k21','k22'):
        value = getattr(args, key, None)
        if value is not None:
            p[key] = value
    mode=getattr(args,'localization_mode','wheel_imu')
    if not getattr(args,'odom_topic',None):
        p['odom_topic']='/odom' if args.operation=='calibrate' else '/localization/fused_odom'
    p['check_robot_connection']=True
    if p.get('timed_disturbance'):raise ValueError('Hardware command/blower disturbance tests are disabled in this transfer workflow')
    if getattr(args,'duration',None) is not None:
        p['experiment_duration'] = args.duration
    nonnegative = {'experiment_duration', 'recovery_wait_time', 'trajectory_ramp_time',
                   'approach_min_linear_velocity', 'timed_disturbance_start'}
    for key,value in p.items():
        if isinstance(value,(float,int)) and not isinstance(value,bool):
            if (not math.isfinite(value) or
                    (key not in SIGNED_PARAMETERS | nonnegative and value <= 0) or
                    (key in nonnegative and value < 0)):
                raise ValueError(f'Invalid hardware parameter {key}')
    if p['command_type'] not in ('auto','twist','twist_stamped'):
        raise ValueError('command_type must be auto, twist or twist_stamped')
    return p


class HardwareController(TurtleBotController):
    """Only adds an arming gate and live interface checks to the original controller."""
    def __init__(self):
        self.motion_enabled = False
        self.valid_samples = 0
        self.first_stamp = None
        super().__init__()
        self.timer.cancel()
        self.watchdog.cancel()

    def _publish(self, v, omega):
        if (v or omega) and not self.motion_enabled:
            raise RuntimeError('Motion is disarmed: on-site approval is required')
        super()._publish(v,omega)

    def _odometry(self, msg):
        previous = self.odom_stamp
        super()._odometry(msg)
        if self.odom_stamp is not None and self.odom_stamp != previous:
            self.valid_samples += 1
            if self.first_stamp is None:self.first_stamp = self.odom_stamp

    def live_checks(self, stationary=False):
        if getattr(self,'require_fused_health',False):
            from .localization.sensor_adapter import require_hardware_health
            require_hardware_health(self)
        if self.done or self.stop_requested:
            raise RuntimeError(self.fault_reason or 'Operator stop requested')
        if self.get_parameter('use_sim_time').value:
            raise RuntimeError('Simulation clock is forbidden in hardware mode')
        if self.pose is None or self.odom_wall is None:
            raise RuntimeError('No valid native odometry')
        now = self.get_clock().now().nanoseconds*1e-9
        age = now-self.odom_stamp
        if age < -self.p['odom_future_tolerance'] or age > self.p['odom_timeout'] or time.monotonic()-self.odom_wall > self.p['wall_timeout']:
            raise RuntimeError(f'Stale/future native odometry, age={age:.4f}s; check clocks and communication')
        if stationary and (abs(self.measured[0])>.01 or abs(self.measured[1])>.05):
            raise RuntimeError('Robot is not stationary; do not arm')
        if not self.p['check_robot_connection']:
            return {'odom_age_s': age, 'odom_samples': self.valid_samples,
                    'command_type': 'geometry_msgs/msg/'+self.message_class.__name__,
                    'motion_enabled': self.motion_enabled, 'connection_check': 'disabled'}
        odom = self.get_publishers_info_by_topic(self.p['odom_topic'])
        if len(odom)!=1 or odom[0].topic_type!='nav_msgs/msg/Odometry':
            raise RuntimeError('Require exactly one nav_msgs/Odometry source on the configured topic')
        if self.publisher is None or not self.publisher.get_subscription_count():
            raise RuntimeError('No compatible velocity receiver')
        publishers = self.get_publishers_info_by_topic(self.p['cmd_vel_topic'])
        if len(publishers)!=1 or publishers[0].node_name!=self.get_name() or publishers[0].node_namespace!=self.get_namespace():
            raise RuntimeError('Conflicting or unverified velocity publisher')
        receivers = self.get_subscriptions_info_by_topic(self.p['cmd_vel_topic'])
        expected = 'geometry_msgs/msg/'+self.message_class.__name__
        for endpoint in receivers:
            if endpoint.topic_type!=expected:
                raise RuntimeError('Velocity receiver message type mismatch')
            # Compare discovered, resolved DDS profiles on both sides. Requested
            # defaults use zero durations; DDS resolves them to infinite values.
            compatible,reason = qos_check_compatible(publishers[0].qos_profile,endpoint.qos_profile)
            if compatible == QoSCompatibility.ERROR:
                raise RuntimeError('Velocity QoS mismatch: '+reason)
        odom_receivers=[e for e in self.get_subscriptions_info_by_topic(self.p['odom_topic'])
                        if e.node_name==self.get_name() and e.node_namespace==self.get_namespace()]
        if len(odom_receivers)!=1:raise RuntimeError('Odometry subscription discovery is incomplete')
        compatible,reason = qos_check_compatible(odom[0].qos_profile,odom_receivers[0].qos_profile)
        if compatible == QoSCompatibility.ERROR:
            raise RuntimeError('Odometry QoS mismatch: '+reason)
        if any('gazebo' in name or name.startswith('phase2_') for name,_ in self.get_node_names_and_namespaces()):
            raise RuntimeError('Simulation nodes detected on the hardware ROS domain; isolate real hardware first')
        if stationary and (abs(self.measured[0])>.01 or abs(self.measured[1])>.05):
            raise RuntimeError('Robot is not stationary; do not arm')
        return {'odom_age_s':age,'odom_samples':self.valid_samples,'command_type':expected,
                'receiver_count':len(receivers),'motion_enabled':self.motion_enabled,
                'odometry_publisher':odom[0].node_namespace.rstrip('/')+'/'+odom[0].node_name,
                'command_receivers':[{'node':e.node_namespace.rstrip('/')+'/'+e.node_name,
                    'reliability':e.qos_profile.reliability.name,'durability':e.qos_profile.durability.name}
                    for e in receivers],
                'receiver_watchdog':'not observable through generic ROS Twist; on-site verification required'}

    def _control_impl(self):
        if self.motion_enabled:
            self.live_checks()
            super()._control_impl()


def readiness(node, timeout=5.):
    deadline = time.monotonic()+timeout
    last = 'No valid interfaces discovered'
    while time.monotonic()<deadline:
        if node.stop_requested or node.done:
            raise RuntimeError(node.fault_reason or 'Stopped during readiness')
        rclpy.spin_once(node,timeout_sec=.03)
        if node.publisher is None:
            node._discover_command_interface()
        try:
            result = node.live_checks(stationary=True)
            if node.valid_samples>=5 and node.odom_stamp-node.first_stamp>=.1:
                node._publish(0,0)
                return result
        except RuntimeError as error:
            last = str(error)
    raise RuntimeError('Readiness failed: '+last)


def ask_live(node, prompt):
    """Keep freshness/ownership checks running while the on-site operator answers."""
    if not sys.stdin.isatty():
        raise RuntimeError('Motion requires an interactive on-site terminal; no --yes bypass exists')
    answer = queue.Queue()
    def read():
        try:answer.put(input(prompt))
        except (EOFError,KeyboardInterrupt):answer.put('')
    threading.Thread(target=read,daemon=True).start()
    while answer.empty():
        rclpy.spin_once(node,timeout_sec=.03)
        node.live_checks(stationary=True)
        node._publish(0,0)
    return answer.get().strip()


def approve(node, args):
    measured = ask_live(node,'Verified receiver command timeout in seconds (unknown/blank blocks motion): ')
    try:timeout = float(measured)
    except ValueError:raise RuntimeError('Receiver timeout is unverified; motion blocked')
    if not math.isfinite(timeout) or not 0<timeout<=1.:
        raise RuntimeError('Require an independently verified receiver timeout of at most 1 second')
    evidence = ask_live(node,'Describe the on-site timeout test or verified firmware evidence (no secrets): ')
    if len(evidence)<12:
        raise RuntimeError('Receiver watchdog evidence is required')
    expected = f'ARM {args.operation} {args.session}'
    motion = ('four 2-second pulses: forward/backward at .03 m/s, left/right at .15 rad/s, with stops'
              if args.operation=='calibrate' else 'the configured approach to the fixed reference start, '
              'heading alignment, then the .5 m amplitude figure-eight using the recorded limits')
    reply = ask_live(node,f'Expected motion: {motion}.\nConfirm clear 3 m x 3 m space, supervision, '
        f'and an accessible independent physical emergency stop.\nType exactly "{expected}" to approve: ')
    if reply!=expected:raise RuntimeError('No on-site motion approval')
    node.live_checks(stationary=True)
    return {'onsite_approval':reply,'receiver_timeout_s':timeout,'receiver_watchdog_evidence':evidence,
            'verification_source':'operator attestation; not independently verified by this software'}


CAL_FIELDS = ['time','elapsed','stage','target_v','target_w','v_cmd','omega_cmd',
              'x','y','theta','v_measured','omega_measured','odom_stamp','odom_age','dt']


def calibration_summary(path):
    data = np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf-8')
    data = np.atleast_1d(data)
    summary = {'measurement_source':'native odometry estimate; no independently measured displacement',
               'updates_applied':False,'motions':{}}
    if not data.size:return summary
    for name in ('forward','backward','left','right'):
        part = data[data['stage']==name]
        if len(part)<2:continue
        linear = name in ('forward','backward')
        signal_data = np.abs(part['v_measured'] if linear else part['omega_measured'])
        target = .03 if linear else .15
        crossed = np.where(signal_data>=.1*target)[0]
        angle = np.unwrap(part['theta'])
        summary['motions'][name] = {
            'observable_response_delay_s':None if not len(crossed) else float(part['elapsed'][crossed[0]]-part['elapsed'][0]),
            'delay_definition':'target onset to first odometry speed >=10% requested speed; includes slew/transport/estimator',
            'odom_forward_displacement_m':float((part['x'][-1]-part['x'][0])*math.cos(angle[0])+
                                                (part['y'][-1]-part['y'][0])*math.sin(angle[0])),
            'odom_heading_change_rad':float(angle[-1]-angle[0]),
            'odom_peak_speed':float(np.max(signal_data))}
    return summary


def calibrate(node, directory):
    previous = (0.,0.)
    beginning = time.monotonic()
    with (directory/'calibration.csv').open('x',newline='') as file:
        writer = csv.writer(file);writer.writerow(CAL_FIELDS)
        for name,v,w in [('forward',.03,0),('backward',-.03,0),('left',0,.15),('right',0,-.15)]:
            for stage,target_v,target_w in [(name,v,w),('stop',0.,0.)]:
                start = last = time.monotonic()
                while time.monotonic()-start<2.:
                    rclpy.spin_once(node,timeout_sec=.01)
                    node.live_checks()
                    now = time.monotonic();dt = now-last
                    if dt<1/node.p['control_frequency']:continue
                    if dt>node.p['max_control_dt']:raise RuntimeError('Unsafe calibration control interval')
                    last=now;p=node.p
                    command = limit_command(target_v,target_w,*previous,dt,p['max_linear_velocity'],
                        p['max_angular_velocity'],p['max_linear_acceleration'],p['max_angular_acceleration'],
                        p['wheel_separation'],p['max_wheel_speed'])
                    node._publish(command.v,command.omega);previous=(command.v,command.omega)
                    stamp = node.get_clock().now().nanoseconds*1e-9
                    writer.writerow([stamp,now-beginning,stage,target_v,target_w,*previous,
                        *node.pose,*node.measured,node.odom_stamp,stamp-node.odom_stamp,dt])
                    file.flush()
                if stage=='stop':
                    node._publish(0,0);previous=(0.,0.)
                    node.live_checks(stationary=True)
    save(directory/'calibration_summary.json',calibration_summary(directory/'calibration.csv'))


def export_session(directory):
    if not directory.is_dir():raise ValueError('Session does not exist')
    tracking = directory/'tracking.csv'
    if tracking.exists():
        params = yaml.safe_load((directory/'controller_parameters.yaml').read_text())['sta_controller']['ros__parameters']
        from .localization.localization_compare import export_hardware_results
        export_hardware_results(directory,params)
    expected = ('calibration.csv','calibration_summary.json','tracking.csv','controller_parameters.yaml',
                'experiment_metadata.json','tracking_metrics.json','trajectory_comparison.png','experiment_status.json')
    files = [p for p in directory.iterdir() if p.is_file() and not p.is_symlink() and p.suffix in ('.csv','.json','.yaml','.png')
             and p.name!='export_manifest.json']
    save(directory/'export_manifest.json',{'missing_artifacts':[name for name in expected if not (directory/name).exists()],
        'odometry_is_ground_truth':False,'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}})
    archive = directory/(directory.name+'_results.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[directory/'export_manifest.json']:z.write(p,arcname=directory.name+'/'+p.name)
    return archive


def operate(args, directory):
    p = parameters(args)
    directory.mkdir(parents=True,exist_ok=True)
    if args.operation!='check':
        (directory/('.'+args.operation+'_started')).open('x').close()
    p['output_directory']=str(directory)
    p['enable_logging']=args.operation=='run'
    name = 'controller_parameters.yaml' if args.operation=='run' else args.operation+'_parameters.yaml'
    parameter_file=directory/name
    parameter_file.write_text(yaml.safe_dump({'sta_controller':{'ros__parameters':p}},sort_keys=False))
    metadata_path=directory/'experiment_metadata.json'
    metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    metadata[args.operation]={'utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),
        'parameters':p,'environment':{k:os.environ.get(k,'') for k in
        ('ROS_DISTRO','ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','RMW_IMPLEMENTATION')},
        'measurement_source':getattr(args,'localization_mode','wheel_imu')+' selected odometry; no independent displacement measurement'}
    save(metadata_path,metadata)
    node=None;fault='';completed=False
    previous_signals={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
    rclpy.init(args=['--ros-args','--params-file',str(parameter_file)],signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    try:
        node=HardwareController()
        node.require_fused_health=getattr(args,'localization_mode','wheel_imu')=='fused'
        if node.require_fused_health:
            from .localization.sensor_adapter import attach_hardware_guard
            attach_hardware_guard(node)
        def stop(signum,frame):node.stop_requested=True
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        ready=readiness(node)
        save(directory/('readiness_'+args.operation+'.json'),ready)
        if args.operation=='check':
            print('Software interfaces ready; NO MOTION. Receiver timeout and physical emergency stop still require on-site verification.')
            completed=True;return
        metadata[args.operation]['operator']=approve(node,args);save(metadata_path,metadata)
        node.motion_enabled=True
        if args.operation=='calibrate':calibrate(node,directory)
        else:
            node.created_wall=time.monotonic()
            node.timer.reset();node.watchdog.reset()
            while not node.done and not node.stop_requested:rclpy.spin_once(node,timeout_sec=.03)
            if node.fault_reason or node.stop_requested:raise RuntimeError(node.fault_reason or 'Operator interrupt')
        completed=True
    except BaseException as error:
        fault=str(error) or type(error).__name__
        raise
    finally:
        zero=False
        if node:
            if fault and not node.done:node._fault(fault)
            node.close();zero=node.publisher is not None
            if node.log_path and node.log_path.exists():
                for suffix,target in [('.csv','tracking.csv'),('.json','tracking_controller_metadata.json'),('.status.json','tracking_status.json')]:
                    source=node.log_path.with_suffix(suffix)
                    if source.exists():source.replace(directory/target)
            node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        for signum,handler in previous_signals.items():signal.signal(signum,handler)
        if args.operation=='calibrate' and (directory/'calibration.csv').exists():
            save(directory/'calibration_summary.json',calibration_summary(directory/'calibration.csv'))
        path=directory/'experiment_status.json'
        status=json.loads(path.read_text()) if path.exists() else {}
        status[args.operation]={'completed':completed,'fault':fault,'zero_commands_sent':zero,
            'physical_stopping_independently_verified':False,'receiver_failure_zero_delivery_not_guaranteed':True}
        save(path,status)
        if args.operation=='run' and (directory/'tracking.csv').exists():
            from .localization.localization_compare import export_hardware_results
            export_hardware_results(directory,p)


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        directory=session_path(args)
        if args.operation=='export':print(export_session(directory))
        else:operate(args,directory)
    except (Exception,KeyboardInterrupt) as error:
        print(f'Hardware operation stopped: {error}. No automatic restart.',file=sys.stderr)
        raise SystemExit(1)


if __name__=='__main__':main()
