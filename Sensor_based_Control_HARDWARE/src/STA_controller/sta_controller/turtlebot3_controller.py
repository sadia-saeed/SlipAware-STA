"""ROS adapter. The timer owns the control law; odometry callbacks only store state."""

import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry, Path as RosPath

from .trajectory import FigureEight
from .super_twisting import SuperTwisting, limit_command, tracking_errors
from .start_pose import StartPoseAcquisition
from .disturbance_recovery import DisturbanceRecovery


DEFAULTS = {
    'control_frequency': 30.0, 'odom_topic': '/odom', 'cmd_vel_topic': '/cmd_vel',
    'command_type': 'auto', 'odom_frame': 'odom', 'base_frame': 'base_footprint',
    'check_robot_connection': True,
    'go_to_start': False, 'start_x': 0.5, 'start_y': 0.5, 'start_yaw': 0.0,
    'start_position_tolerance': 0.03, 'start_yaw_tolerance': 0.05,
    'approach_max_linear_velocity': 0.08, 'approach_max_angular_velocity': 0.5,
    'approach_min_linear_velocity': 0.015,
    'approach_min_angular_velocity': 0.0,
    'approach_position_gain': 0.6, 'approach_yaw_gain': 1.5,
    'start_approach_speed_scale': 1.0,
    'approach_settle_time': 0.5, 'approach_timeout': 180.0,
    'disturbance_recovery': False,
    'hold_on_pose_deviation': False,
    'rejoin_on_pose_deviation': True,
    'rejoin_max_linear_velocity': 0.12,
    'rejoin_max_angular_velocity': 0.8,
    'rejoin_forward_distance': 0.03,
    'recovery_position_trigger': 0.015, 'recovery_heading_trigger': 0.15,
    'recovery_position_tolerance': 0.005, 'recovery_heading_tolerance': 0.05,
    'finish_position_tolerance': 0.0,  # 0 inherits recovery_position_tolerance.
    'recovery_settle_time': 0.5, 'recovery_timeout': 45.0, 'recovery_wait_time': 0.0,
    'timed_disturbance': False, 'timed_disturbance_start': 40.0,
    'timed_disturbance_end': 42.0, 'timed_disturbance_linear_velocity': 0.05,
    'timed_disturbance_angular_velocity': 0.4,
    'trajectory_ramp_time': 2.0,
    'recovery_restart_ramp_time': 0.0,
    'resume_after_odom_gap': False, 'odom_gap_timeout': 2.0,
    'odom_resume_samples': 3,
    'odom_timeout': 0.25, 'odom_future_tolerance': 0.02,
    'wall_timeout': 1.0, 'max_control_dt': 0.1,
    'startup_timeout': 30.0, 'delta1': 0.9, 'delta2': 3.0,
    'k11': 0.12, 'k12': 0.01, 'k21': 0.4, 'k22': 0.03,
    'trajectory_amplitude_x': 0.5, 'trajectory_amplitude_y': 0.5,
    'trajectory_frequency': 0.08, 'experiment_duration': 0.0,
    'max_linear_velocity': 0.22, 'max_angular_velocity': 2.84,
    'max_linear_acceleration': 0.2, 'max_angular_acceleration': 1.0,
    'wheel_separation': 0.16, 'max_wheel_speed': 0.22,
    'enable_logging': True, 'output_directory': '~/.ros/sta_controller',
    'auto_export_results': True,
    'publish_paths': True, 'path_frequency': 5.0, 'path_max_poses': 2000,
}
CSV_FIELDS = [
    'sim_time', 'elapsed', 'dt', 'wall_time', 'odom_stamp', 'odom_age',
    'xd', 'yd', 'theta_d', 'x', 'y', 'theta', 'v_measured', 'omega_measured',
    'v_ref', 'omega_ref', 'e1', 'e2', 'e3', 'sigma1', 'sigma2',
    'z1', 'z2', 'z1_next', 'z2_next', 'u1', 'u2', 'v_raw', 'omega_raw',
    'v_cmd', 'omega_cmd', 'velocity_limited', 'rate_limited',
    'reference_elapsed', 'recovering', 'recovery_waiting', 'feedback_paused_seconds',
    'timed_disturbance_active',
    'tracking_deviation',
    'path_rejoining',
    'recovery_phase',
    'completed_path_phase', 'rejoin_phase_floor',
]
SIGNED_PARAMETERS = {'start_x', 'start_y', 'start_yaw',
                     'timed_disturbance_linear_velocity', 'timed_disturbance_angular_velocity'}
APPROACH_FIELDS = ['sim_time', 'elapsed', 'dt', 'phase', 'x', 'y', 'theta',
                   'target_x', 'target_y', 'target_yaw', 'distance', 'heading_error',
                   'v_cmd', 'omega_cmd', 'v_measured', 'omega_measured', 'odom_age']


class TurtleBotController(Node):
    def __init__(self):
        super().__init__('sta_controller')
        self.p = {key: self.declare_parameter(key, value).value for key, value in DEFAULTS.items()}
        self._validate_parameters()
        p = self.p
        self.controller = SuperTwisting(p['k11'], p['k12'], p['k21'], p['k22'],
                                        p['delta1'], p['delta2'])
        self.trajectory = FigureEight(p['trajectory_amplitude_x'], p['trajectory_amplitude_y'],
                                      p['trajectory_frequency'])
        start_scale = p['start_approach_speed_scale']
        self.acquisition = StartPoseAcquisition(
            p['start_x'], p['start_y'], p['start_yaw'],
            p['start_position_tolerance'], p['start_yaw_tolerance'],
            p['approach_max_linear_velocity']*start_scale, p['approach_max_angular_velocity']*start_scale,
            p['approach_position_gain']*start_scale, p['approach_yaw_gain'], p['approach_settle_time'],
            min_v=p['approach_min_linear_velocity'], min_omega=p['approach_min_angular_velocity'])
        if p['go_to_start']:
            self.trajectory.align(*self.acquisition.goal)
        self.duration = p['experiment_duration'] or self.trajectory.period
        self.recovery = DisturbanceRecovery(
            p['recovery_position_trigger'], p['recovery_heading_trigger'],
            p['recovery_position_tolerance'], p['recovery_heading_tolerance'],
            p['recovery_settle_time'], p['recovery_timeout'], approach_options=dict(
                max_v=p['approach_max_linear_velocity'], max_omega=p['approach_max_angular_velocity'],
                position_gain=p['approach_position_gain'], yaw_gain=p['approach_yaw_gain'],
                min_v=p['approach_min_linear_velocity'], min_omega=p['approach_min_angular_velocity']),
            ramp_time=p['trajectory_ramp_time'],
            wait_time=p['recovery_wait_time'], timed_disturbance=p['timed_disturbance'],
            timed_start=p['timed_disturbance_start'], timed_end=p['timed_disturbance_end'],
            timed_linear_velocity=p['timed_disturbance_linear_velocity'],
            timed_angular_velocity=p['timed_disturbance_angular_velocity'],
            hold_on_pose_deviation=p['hold_on_pose_deviation'],
            rejoin_on_pose_deviation=p['rejoin_on_pose_deviation'],
            rejoin_forward_distance=p['rejoin_forward_distance'],
            finish_position_tolerance=p['finish_position_tolerance'] or None,
            restart_ramp_time=max(p['trajectory_ramp_time'], p['recovery_restart_ramp_time']),
            capture_options=dict(max_v=min(p['rejoin_max_linear_velocity'], p['max_linear_velocity']),
                                 max_omega=min(p['rejoin_max_angular_velocity'], p['max_angular_velocity']))
        ) if p['disturbance_recovery'] else None
        self._check_reference_limits()
        self.pose = None
        self.current_reference = None
        self.odom_stamp = None
        self.odom_wall = None
        self.future_odom_warning_sent = False
        self.measured = (0.0, 0.0)
        self.publisher = None
        self.message_class = None
        self.start_time = None
        self.operation_start_time = None
        self.phase = 'waiting_for_odometry'
        self.approach_samples = 0
        self.last_control = None
        self.last_clock = None
        self.last_clock_wall = time.monotonic()
        self.created_wall = time.monotonic()
        self.last_startup_diagnostic_wall = self.created_wall
        self.feedback_hold = None
        self.feedback_holds = []
        self.feedback_resume_samples = 0
        self.feedback_paused_seconds = 0.0
        self.tracking_feedback_paused_seconds = 0.0
        self.previous = (0.0, 0.0)
        self.last_path = -math.inf
        self.done = False
        self.fault_reason = ''
        self.stop_requested = False
        self.rows = 0
        self.log_file = None
        self.writer = None
        self.log_path = None
        self.approach_file = None
        self.approach_writer = None
        self.approach_path = None
        if p['enable_logging']:
            directory = Path(p['output_directory']).expanduser()
            directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
            self.log_path = directory / f'sta_{stamp}.csv'
            self.log_file = self.log_path.open('x', newline='', buffering=1)
            self.writer = csv.DictWriter(self.log_file, fieldnames=CSV_FIELDS)
            self.writer.writeheader()
            if p['go_to_start']:
                self.approach_path = directory / f'approach_{stamp}.csv'
                self.approach_file = self.approach_path.open('x', newline='', buffering=1)
                self.approach_writer = csv.DictWriter(self.approach_file, fieldnames=APPROACH_FIELDS)
                self.approach_writer.writeheader()
            self.log_path.with_suffix('.json').write_text(json.dumps({
                'parameters': p, 'use_sim_time': self.get_parameter('use_sim_time').value,
                'gain_status': 'experimental; no LMI certificate',
                'integration': 'forward Euler, command uses z[k]',
                'reference_minimum_speed': self.trajectory.minimum_speed,
                'duration': self.duration,
                'reference_timing': {
                    'ramp_time': p['trajectory_ramp_time'] if self.recovery else 0.0,
                    'restart_ramp_time': self.recovery.restart_timing.ramp_time if self.recovery else 0.0,
                    'phase_duration': self.duration,
                    'unpaused_motion_duration': self.duration+min(self.duration, p['trajectory_ramp_time'])
                        if self.recovery else self.duration,
                },
                'fixed_start_pose': self.acquisition.goal if p['go_to_start'] else None,
                'approach_csv': str(self.approach_path) if self.approach_path else None,
            }, indent=2))
            self.get_logger().info(f'CSV: {self.log_path}')
        self.subscription = self.create_subscription(
            Odometry, p['odom_topic'], self._odometry, qos_profile_sensor_data)
        self.desired_path = RosPath()
        self.actual_path = RosPath()
        self.path_publishers = None
        if p['publish_paths']:
            path_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                  reliability=ReliabilityPolicy.RELIABLE)
            self.path_publishers = (
                self.create_publisher(RosPath, '~/desired_path', path_qos),
                self.create_publisher(RosPath, '~/actual_path', path_qos))
            if p['go_to_start']:
                # Publish the entire fixed curve before any motion or feedback.
                self._build_reference_path()
                self.path_publishers[0].publish(self.desired_path)
        self.timer = self.create_timer(1.0/p['control_frequency'], self._control)
        # This timer still runs when Gazebo's ROS clock is paused or disappears.
        self.watchdog = self.create_timer(0.05, self._watchdog,
                                         clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.add_on_set_parameters_callback(self._reject_live_changes)
        if not p['check_robot_connection']:
            self._discover_command_interface()
            self.get_logger().info('Robot connection check disabled; waiting for native odometry.')
        self.get_logger().warning('Experimental STA gains: no formal stability claim. '
                                  'Velocity and slew limits are outside the paper control law.')

    def _reject_live_changes(self, parameters):
        return SetParametersResult(successful=False,
                                   reason='Restart the experiment to change parameters')

    def _validate_parameters(self):
        p = self.p
        for key, value in p.items():
            if isinstance(value, (float, int)) and not isinstance(value, bool):
                if not math.isfinite(value):
                    raise ValueError(f'{key} must be finite')
                if key not in SIGNED_PARAMETERS | {'experiment_duration', 'trajectory_ramp_time',
                                                   'approach_min_linear_velocity', 'approach_min_angular_velocity',
                                                   'finish_position_tolerance', 'recovery_wait_time',
                                                   'timed_disturbance_start', 'recovery_restart_ramp_time'} and value <= 0:
                    raise ValueError(f'{key} must be positive')
        if p['timed_disturbance'] and not p['disturbance_recovery']:
            raise ValueError('timed_disturbance requires disturbance_recovery; enable a test through the hardware launch')
        if p['timed_disturbance']:
            v, w = p['timed_disturbance_linear_velocity'], p['timed_disturbance_angular_velocity']
            if (abs(v) > p['max_linear_velocity'] or abs(w) > p['max_angular_velocity'] or
                    abs(v)+.5*p['wheel_separation']*abs(w) > p['max_wheel_speed']):
                raise ValueError('Timed disturbance command exceeds configured platform speed/wheel limits')
        if p['trajectory_ramp_time'] < 0:
            raise ValueError('trajectory_ramp_time must be nonnegative')
        if p['recovery_restart_ramp_time'] < 0:
            raise ValueError('recovery_restart_ramp_time must be nonnegative')
        if not 0 <= p['recovery_wait_time'] < p['recovery_timeout']:
            raise ValueError('recovery_wait_time must be nonnegative and shorter than recovery_timeout')
        if not 0 <= p['approach_min_linear_velocity'] <= p['approach_max_linear_velocity']:
            raise ValueError('approach_min_linear_velocity must be within [0, approach_max_linear_velocity]')
        if not 0 <= p['approach_min_angular_velocity'] <= p['approach_max_angular_velocity']:
            raise ValueError('approach_min_angular_velocity must be within [0, approach_max_angular_velocity]')
        if p['finish_position_tolerance'] < 0:
            raise ValueError('finish_position_tolerance must be nonnegative; 0 inherits recovery tolerance')
        if p['experiment_duration'] < 0 or p['command_type'] not in ('auto', 'twist', 'twist_stamped'):
            raise ValueError('Invalid experiment_duration or command_type')
        if not p['check_robot_connection'] and p['command_type'] == 'auto':
            raise ValueError('Select twist or twist_stamped when check_robot_connection is false')
        if not 0 < p['delta1'] < 1:
            raise ValueError('Require 0 < delta1 < 1')
        if p['max_control_dt'] < 1.0/p['control_frequency']:
            raise ValueError('max_control_dt is less than the nominal timer period')
        if p['odom_timeout'] <= 1.0/p['control_frequency']:
            raise ValueError('odom_timeout is shorter than a timer period')
        if p['odom_future_tolerance'] > min(.1, p['odom_timeout']):
            raise ValueError('odom_future_tolerance must not exceed 0.1 s or odom_timeout')
        if not p['odom_frame'] or not p['base_frame'] or p['path_max_poses'] < 2:
            raise ValueError('Frames must be nonempty and path_max_poses >= 2')
        if not 0 < p['start_yaw_tolerance'] < math.pi:
            raise ValueError('start_yaw_tolerance must be between 0 and pi')
        if p['resume_after_odom_gap'] and p['odom_gap_timeout'] <= p['odom_timeout']:
            raise ValueError('odom_gap_timeout must exceed odom_timeout')
        if not isinstance(p['odom_resume_samples'], int) or p['odom_resume_samples'] < 1:
            raise ValueError('odom_resume_samples must be a positive integer')

    def _check_reference_limits(self):
        # Sampling checks feasibility; minimum_speed is computed analytically.
        p = self.p
        if self.recovery and p['trajectory_ramp_time'] > 0:
            span = self.duration+min(self.duration, p['trajectory_ramp_time'])
            refs = [self.recovery.timing.sample(self.trajectory, span*i/4096, self.duration)[0]
                    for i in range(4097)]
        else:
            span = self.trajectory.period
            refs = [self.trajectory.sample(span*i/4096) for i in range(4097)]
        max_v = max(r.v for r in refs)
        max_w = max(abs(r.omega) for r in refs)
        max_wheel = max(r.v+0.5*p['wheel_separation']*abs(r.omega) for r in refs)
        h = span/4096
        accel = max(abs(b.v-a.v)/h for a, b in zip(refs, refs[1:]))
        angular_accel = max(abs(b.omega-a.omega)/h for a, b in zip(refs, refs[1:]))
        if (max_v > p['max_linear_velocity'] or max_w > p['max_angular_velocity'] or
                max_wheel > p['max_wheel_speed'] or accel > p['max_linear_acceleration'] or
                angular_accel > p['max_angular_acceleration']):
            raise ValueError('Reference exceeds configured platform speed/acceleration limits; '
                             'reduce trajectory_frequency, increase trajectory_ramp_time or change geometry')
        self.get_logger().info(f'Reference: v=[{min(r.v for r in refs):.4f}, '
                               f'{max_v:.4f}] m/s, max |omega|={max_w:.4f} rad/s')
        if self.recovery and p['trajectory_ramp_time'] > 0:
            self.get_logger().info(f'Smooth reference start/stop: ramp={p["trajectory_ramp_time"]:.2f}s; '
                                   'full geometric path is preserved')
        if self.recovery and p['hold_on_pose_deviation']:
            self.get_logger().info('Blower mode: freeze the reference on measured deviation, '
                                   'return to the held pose and settle before resuming')
        elif self.recovery and p['rejoin_on_pose_deviation']:
            self.get_logger().info(
                f'Blower mode: forward-only capture, first target approximately '
                f'{p["rejoin_forward_distance"]:.3f} m ahead of completed progress; '
                'targets cannot move backwards; reverse linear commands are blocked')
        elif self.recovery and p['timed_disturbance']:
            self.get_logger().info('Coded disturbance enabled; automatic blower path rejoining is disabled')

    def _discover_command_interface(self):
        supported = {'geometry_msgs/msg/Twist': Twist, 'geometry_msgs/msg/TwistStamped': TwistStamped}
        selected = {'twist': 'geometry_msgs/msg/Twist',
                    'twist_stamped': 'geometry_msgs/msg/TwistStamped'}.get(self.p['command_type'])
        if self.p['check_robot_connection']:
            endpoints = self.get_subscriptions_info_by_topic(self.p['cmd_vel_topic'])
            types = {e.topic_type for e in endpoints}
        else:
            types = {selected}
        if not types:
            return
        if len(types) != 1 or not types <= supported.keys() or (selected and selected not in types):
            self._fault(f'Unsupported or conflicting command subscriber types: {types}')
            return
        if self.get_publishers_info_by_topic(self.p['cmd_vel_topic']):
            self._fault('Another velocity publisher is active; exclusive command ownership required')
            return
        actual = next(iter(types))
        self.message_class = supported[actual]
        self.publisher = self.create_publisher(self.message_class, self.p['cmd_vel_topic'], 1)
        self.get_logger().info(f'Command interface: {actual}')
        self._publish(0.0, 0.0)

    def _odometry(self, msg):
        if self.done:
            return
        pos, q = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        values = (pos.x, pos.y, q.x, q.y, q.z, q.w,
                  msg.twist.twist.linear.x, msg.twist.twist.angular.z, stamp)
        norm = math.sqrt(sum(v*v for v in (q.x, q.y, q.z, q.w)))
        if not all(math.isfinite(v) for v in values) or not math.isfinite(norm) or norm < 1e-9:
            self._fault('Invalid odometry pose, quaternion, stamp, or velocity')
            return
        if msg.header.frame_id != self.p['odom_frame'] or msg.child_frame_id != self.p['base_frame']:
            self._fault(f'Unexpected odometry frames {msg.header.frame_id} -> {msg.child_frame_id}')
            return
        if self.odom_stamp is not None and stamp <= self.odom_stamp:
            if stamp < self.odom_stamp:
                self._fault('Odometry timestamp moved backwards; restart after simulation reset')
            return  # Duplicate stamps do not refresh the wall watchdog.
        x, y, z, w = (v/norm for v in (q.x, q.y, q.z, q.w))
        theta = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        self.pose = (pos.x, pos.y, theta)
        self.measured = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)
        self.odom_stamp, self.odom_wall = stamp, time.monotonic()
        if self.feedback_hold is not None:
            age = self.get_clock().now().nanoseconds*1e-9-stamp
            if -self.p['odom_future_tolerance'] <= age <= self.p['odom_timeout'] and stamp > self.feedback_hold['started_ros']:
                self.feedback_resume_samples += 1
            else:
                self.feedback_resume_samples = 0

    def _check_feedback(self, now, wall):
        """Zero immediately on stale feedback; optionally wait for a bounded return."""
        age = now-self.odom_stamp
        if age < -self.p['odom_future_tolerance']:
            self._fault(f'Stale or future odometry: age={age:.4f}s; '
                        f'future tolerance={self.p["odom_future_tolerance"]:.3f}s; '
                        'check clock synchronization on the robot and PC')
            return False
        if age < -.02 and not self.future_odom_warning_sent:
            self.future_odom_warning_sent = True
            self.get_logger().warning(
                f'Odometry timestamp leads this PC by {-age*1000:.1f} ms, within the '
                f'configured {self.p["odom_future_tolerance"]*1000:.0f} ms tolerance; '
                'check clock synchronization on both computers')
        stale = age > self.p['odom_timeout'] or wall-self.odom_wall > self.p['wall_timeout']
        if self.feedback_hold is None:
            if not stale:
                return True
            if not self.p['resume_after_odom_gap'] or self.operation_start_time is None:
                self._fault(f'Stale or future odometry: age={age:.4f}s')
                return False
            self.feedback_hold = dict(
                started_ros=self.last_control if self.last_control is not None else now,
                detected_ros=now, started_wall=wall, odom_age=age,
                loss_age=max(age, wall-self.odom_wall),
                original_phase=self.phase, resumed=False)
            self.feedback_holds.append(self.feedback_hold)
            self.feedback_resume_samples = 0
            self.phase = 'waiting_for_fresh_odometry'
            self.get_logger().warning(
                f'Odometry gap: age={age:.4f}s; zero command sent and reference paused. '
                f'Waiting up to {self.p["odom_gap_timeout"]:.1f}s for '
                f'{self.p["odom_resume_samples"]} fresh samples.')
        hold = self.feedback_hold
        self._publish(0.0, 0.0)
        self.previous = (0.0, 0.0)
        self.last_control = now
        # A pause has both a ROS and wall-time bound. Fresh messages arriving
        # after the deadline cannot silently revive an expired hold.
        if max(now-hold['detected_ros'], wall-hold['started_wall'])+hold['loss_age'] >= self.p['odom_gap_timeout']:
            self._fault('Odometry did not recover within the bounded feedback wait; check robot bringup/network')
            return False
        if stale:
            self.feedback_resume_samples = 0
        elif self.feedback_resume_samples >= self.p['odom_resume_samples']:
            paused = now-hold['started_ros']
            self.feedback_paused_seconds += paused
            if self.start_time is not None:
                self.tracking_feedback_paused_seconds += paused
            else:
                # A feedback gap must not consume the start-acquisition budget
                # or count toward its continuous stopped-pose settling time.
                self.operation_start_time += paused
                self.acquisition.settled_for = 0.0
            if self.recovery:
                if self.recovery.acquisition is not None:
                    self.recovery.acquisition.settled_for = 0.0
                self.recovery.settled_for = 0.0
                self.recovery.add_feedback_pause(paused)
            hold.update(resumed=True, ended_ros=now, paused_seconds=paused)
            self.phase = hold['original_phase']
            self.feedback_hold = None
            self.feedback_resume_samples = 0
            self.get_logger().info(
                f'Fresh odometry restored after {paused:.3f}s; resuming from the held reference. '
                'Velocity ramps restart from zero.')
        # Also hold zero during the release tick; the next tick has a normal dt.
        return False

    def _watchdog(self):
        try:
            self._watchdog_impl()
        except Exception as error:
            self._fault(f'Watchdog exception: {error}')

    def _report_waiting_for_odometry(self, wall):
        if self.pose is not None or wall-self.last_startup_diagnostic_wall < 5.0:
            return
        self.last_startup_diagnostic_wall = wall
        topic = self.p['odom_topic']
        publishers = self.get_publishers_info_by_topic(topic)
        types = {endpoint.topic_type for endpoint in publishers}
        if not publishers:
            detail = 'no publisher is visible'
        elif 'nav_msgs/msg/Odometry' not in types:
            detail = f'publisher has unexpected message types {sorted(types)}'
        else:
            detail = 'publisher is visible but no odometry message has arrived; check DDS/network settings'
        self.get_logger().warning(
            f'Waiting for {topic}: {detail}. '
            f'ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID", "0")}, '
            f'ROS_LOCALHOST_ONLY={os.environ.get("ROS_LOCALHOST_ONLY", "0")}. '
            'Run turtlebot3_bringup robot.launch.py on the robot with the same ROS domain '
            'and ROS_LOCALHOST_ONLY=0 for Wi-Fi. STA waits without motion until odometry arrives.')

    def _watchdog_impl(self):
        if self.done:
            return
        wall = time.monotonic()
        now = self.get_clock().now().nanoseconds*1e-9
        if self.last_clock is not None and now < self.last_clock:
            self._fault('ROS clock moved backwards; restart experiment')
            return
        if self.last_clock is None or now > self.last_clock:
            self.last_clock_wall = wall
        self.last_clock = now
        if self.publisher is None:
            self._discover_command_interface()
        if self.operation_start_time is None:
            self._report_waiting_for_odometry(wall)
            if self.p['check_robot_connection'] and wall-self.created_wall > self.p['startup_timeout']:
                self._fault('Timed out waiting for valid odometry, clock, and command subscriber')
            return
        if (wall-self.last_clock_wall > self.p['wall_timeout'] or
                (not self.p['resume_after_odom_gap'] and wall-self.odom_wall > self.p['wall_timeout'])):
            self._fault('Odometry or ROS clock stopped (wall watchdog)')
        elif self.p['check_robot_connection'] and not self.publisher.get_subscription_count():
            self._fault('Velocity command subscriber disappeared')
        elif len(self.get_publishers_info_by_topic(self.p['cmd_vel_topic'])) > 1:
            self._fault('Another velocity command publisher appeared')
        elif self.p['resume_after_odom_gap']:
            self._check_feedback(now, wall)

    def _control(self):
        if self.done:
            return
        try:
            self._control_impl()
        except Exception as error:
            self._fault(f'Control exception: {error}')

    def _control_impl(self):
        if self.pose is None or self.publisher is None:
            return
        if self.p['check_robot_connection'] and not self.publisher.get_subscription_count():
            return
        now = self.get_clock().now().nanoseconds*1e-9
        if self.get_parameter('use_sim_time').value and now <= 0:
            return
        age = now-self.odom_stamp
        if not self._check_feedback(now, time.monotonic()):
            return
        if self.operation_start_time is None:
            self.operation_start_time = now
            self.last_control = now
            if self.p['go_to_start']:
                self.phase = 'go_to_start'
                distance = math.hypot(self.pose[0]-self.acquisition.goal[0],
                                      self.pose[1]-self.acquisition.goal[1])
                self.get_logger().info(f'Initial pose {self.pose} -> fixed start {self.acquisition.goal} '
                                       f'in {self.p["odom_frame"]}; approach distance={distance:.3f} m')
            else:
                self.trajectory.align(*self.pose)
                self.start_time = now
                self.phase = 'tracking'
                self.get_logger().info(f'Reference aligned at {self.pose}; duration={self.duration:.3f}s')
                if self.path_publishers:
                    self._build_reference_path()
            self._publish_paths(0.0)
            return
        dt = now-self.last_control
        if dt <= 0 or dt > self.p['max_control_dt']:
            self._fault(f'Unsafe control interval dt={dt:.6f}s')
            return
        self.last_control = now
        if self.start_time is None:
            self._approach_start(now, dt, age)
            return
        elapsed = now-self.start_time
        progress_elapsed = elapsed-self.tracking_feedback_paused_seconds
        reference_elapsed = progress_elapsed
        recovering = False
        if self.recovery:
            event_count, was_active = len(self.recovery.events), self.recovery.active
            was_waiting = self.recovery.waiting
            was_injecting = self.recovery.injecting
            was_rejoining = self.recovery.rejoining
            tracking_event_count = len(self.recovery.tracking_error_events)
            was_tracking_deviation = self.recovery.tracking_deviation is not None
            stopped = (abs(self.previous[0]) < .003 and abs(self.previous[1]) < .02 and
                       abs(self.measured[0]) < .015 and abs(self.measured[1]) < .05)
            ref = self.recovery.update(progress_elapsed, dt, self.pose, self.trajectory, self.duration, stopped)
            reference_elapsed = self.recovery.reference_elapsed
            recovering = self.recovery.active or was_active or len(self.recovery.events) > event_count
            self.phase = 'recovering_disturbance' if recovering else 'tracking'
            if self.recovery.waiting:
                self.phase = 'waiting_after_disturbance'
            if self.recovery.injecting:
                self.phase = 'timed_disturbance'
            if self.recovery.tracking_deviation is not None:
                self.phase = 'tracking_with_deviation'
            if self.recovery.rejoining:
                self.phase = 'rejoining_path'
            if len(self.recovery.tracking_error_events) > tracking_event_count:
                event = self.recovery.tracking_error_events[-1]
                self.get_logger().info(
                    f'Tracking deviation at reference t={reference_elapsed:.3f}s: '
                    f'position error={event["initial_position_error_m"]:.3f} m, '
                    f'heading error={event["initial_heading_error_rad"]:.3f} rad; '
                    + ('capturing the nearby curve while moving'
                     if self.recovery.rejoining else 'STA remains active and the reference keeps advancing'))
            if (was_tracking_deviation and self.recovery.tracking_deviation is None and
                    self.recovery.tracking_error_events[-1]['recovered']):
                self.get_logger().info(f'Path rejoined at reference t={reference_elapsed:.3f}s; '
                                       f'recovery={self.recovery.tracking_error_events[-1]["recovery_seconds"]:.3f}s; '
                                       'continuing the reference trajectory from here without stopping')
                if was_rejoining:
                    self.controller.reset()
                    self.controller.z2 = -self.recovery.path_capture.angular_bias
            if len(self.recovery.events) > event_count:
                event = self.recovery.events[-1]
                self.get_logger().info(f'Hold reference at t={reference_elapsed:.3f}s: {event["reason"]}; '
                    f'position error={event["initial_position_error_m"]:.3f} m, '
                    f'heading error={event["initial_heading_error_rad"]:.3f} rad')
                if self.recovery.waiting:
                    self.get_logger().info(
                        f'Stopping, then waiting {self.recovery.wait_time:.2f}s '
                        'continuously at rest before pose recovery')
                if self.recovery.injecting:
                    self.get_logger().info(
                        f'Timed command disturbance: {self.recovery.timed_end-self.recovery.timed_start:.2f}s, '
                        f'v={self.recovery.timed_linear_velocity:.3f} m/s, '
                        f'omega={self.recovery.timed_angular_velocity:.3f} rad/s; '
                        'then return to the held reference without a disturbance wait')
            if was_injecting and not self.recovery.injecting:
                self.get_logger().info('Timed disturbance ended; returning to the held reference without a timed wait')
            if was_waiting and not self.recovery.waiting:
                self.get_logger().info('Disturbance wait complete; returning to the held reference pose')
            if was_active and not self.recovery.active:
                self.controller.reset()
                event = self.recovery.events[-1]
                self.get_logger().info(
                    f'Held pose recovered in odom: position error={event["final_position_error_m"]:.4f} m, '
                    f'heading error={event["final_heading_error_rad"]:.4f} rad; '
                    f'resuming from held reference t={self.recovery.reference_elapsed:.6f}s')
        if (self.recovery.complete if self.recovery else progress_elapsed >= self.duration):
            self.done = True
            self.phase = 'complete'
            self._publish(0.0, 0.0)
            self.get_logger().info(f'Experiment complete: {self.rows} samples; zero command sent')
            return
        if not self.recovery:
            ref = self.trajectory.sample(progress_elapsed)
        self.current_reference = ref
        capture_command = self.recovery is not None and self.recovery.rejoining
        if recovering or capture_command:
            target = self.recovery.command
            v_raw, omega_raw = target.v, target.omega
            e1, e2, e3 = tracking_errors(self.pose, ref)
            # STA is paused in this mode; blank fields mark unused STA outputs.
            diagnostics = dict(e1=e1, e2=e2, e3=e3, sigma1=None, sigma2=None,
                               z1=self.controller.z1, z2=self.controller.z2,
                               z1_next=self.controller.z1, z2_next=self.controller.z2,
                               u1=None, u2=None)
        else:
            c = self.controller.update(
                self.pose, ref, dt,
                integrate_longitudinal=not (self.recovery is not None and self.recovery.rejoining))
            v_raw, omega_raw = c.v, c.omega
            diagnostics = {k: v for k, v in asdict(c).items() if k not in ('v', 'omega')}
        command = self._limited_publish(v_raw, omega_raw, dt)
        if self.writer:
            row = {'sim_time': now, 'elapsed': elapsed, 'dt': dt,
                   'wall_time': time.monotonic()-self.created_wall,
                   'odom_stamp': self.odom_stamp, 'odom_age': age,
                   'xd': ref.x, 'yd': ref.y, 'theta_d': ref.theta,
                   'x': self.pose[0], 'y': self.pose[1], 'theta': self.pose[2],
                   'v_measured': self.measured[0], 'omega_measured': self.measured[1],
                   'v_ref': ref.v, 'omega_ref': ref.omega,
                   **diagnostics,
                   'v_raw': v_raw, 'omega_raw': omega_raw,
                   'v_cmd': command.v, 'omega_cmd': command.omega,
                   'velocity_limited': int(command.velocity_limited),
                   'rate_limited': int(command.rate_limited),
                   'reference_elapsed': reference_elapsed, 'recovering': int(recovering or capture_command),
                   'recovery_waiting': int(self.recovery is not None and self.recovery.waiting),
                   'timed_disturbance_active': int(self.recovery is not None and self.recovery.injecting),
                   'tracking_deviation': int(self.recovery is not None and self.recovery.tracking_deviation is not None),
                   'path_rejoining': int(self.recovery is not None and self.recovery.rejoining),
                   'recovery_phase': self.recovery.command.phase if recovering or capture_command else '',
                   'completed_path_phase': self.recovery.completed_path_phase if self.recovery else '',
                   'rejoin_phase_floor': self.recovery.rejoin_phase_floor if capture_command else '',
                   'feedback_paused_seconds': self.feedback_paused_seconds}
            self.writer.writerow(row)
        self.rows += 1
        self._publish_paths(elapsed)

    def _limited_publish(self, v, omega, dt):
        p = self.p
        forward_limited = self.recovery is not None and self.recovery.forward_only and v < 0.
        if forward_limited:
            v = 0.
        command = limit_command(v, omega, *self.previous, dt,
                                p['max_linear_velocity'], p['max_angular_velocity'],
                                p['max_linear_acceleration'], p['max_angular_acceleration'],
                                p['wheel_separation'], p['max_wheel_speed'])
        if forward_limited:
            command = replace(command, velocity_limited=True)
        self._publish(command.v, command.omega)
        self.previous = (command.v, command.omega)
        return command

    def _approach_start(self, now, dt, age):
        if now - self.operation_start_time >= self.p['approach_timeout']:
            self._fault('Timed out acquiring the fixed trajectory start pose')
            return
        stopped = (abs(self.previous[0]) < 0.003 and abs(self.previous[1]) < 0.02
                   and abs(self.measured[0]) < 0.015 and abs(self.measured[1]) < 0.05)
        target = self.acquisition.update(self.pose, dt, stopped)
        if target.phase != self.phase:
            self.get_logger().info(f'Start acquisition: {target.phase}; distance={target.distance:.3f} m, heading error={target.heading_error:.3f} rad')
        self.phase = target.phase
        command = self._limited_publish(target.v, target.omega, dt)
        self.approach_samples += 1
        if self.approach_writer:
            self.approach_writer.writerow(dict(
                sim_time=now, elapsed=now-self.operation_start_time, dt=dt, phase=self.phase,
                x=self.pose[0], y=self.pose[1], theta=self.pose[2],
                target_x=self.acquisition.goal[0], target_y=self.acquisition.goal[1],
                target_yaw=self.acquisition.goal[2], distance=target.distance,
                heading_error=target.heading_error, v_cmd=command.v, omega_cmd=command.omega,
                v_measured=self.measured[0], omega_measured=self.measured[1], odom_age=age))
        self._publish_paths(now-self.operation_start_time)
        if target.ready:
            self._publish(0.0, 0.0)
            self.previous = (0.0, 0.0)
            self.controller.reset()
            self.start_time = now
            self.phase = 'tracking'
            self.last_path = -math.inf
            self.get_logger().info(f'Fixed start reached; STA tracking begins now for {self.duration:.3f}s')

    def _build_reference_path(self):
        """Visualization samples a full period; it never advances the reference clock."""
        path = RosPath()
        path.header.frame_id = self.p['odom_frame']
        path.header.stamp = self.get_clock().now().to_msg()
        count = min(801, self.p['path_max_poses'])
        for i in range(count):
            ref = self.trajectory.sample(self.trajectory.period * i / (count-1))
            point = PoseStamped()
            point.header.frame_id = path.header.frame_id
            point.header.stamp = path.header.stamp
            point.pose.position.x, point.pose.position.y = ref.x, ref.y
            point.pose.orientation.z = math.sin(ref.theta/2)
            point.pose.orientation.w = math.cos(ref.theta/2)
            path.poses.append(point)
        self.desired_path = path

    def _publish_paths(self, elapsed):
        p = self.p
        if self.path_publishers and elapsed-self.last_path >= 1/p['path_frequency']:
            self.last_path = elapsed
            stamp = self.get_clock().now().to_msg()
            self.desired_path.header.stamp = stamp
            for point in self.desired_path.poses:
                point.header.stamp = stamp
            self.path_publishers[0].publish(self.desired_path)
            point = PoseStamped()
            point.header.frame_id = p['odom_frame']
            point.header.stamp = stamp
            point.pose.position.x, point.pose.position.y = self.pose[:2]
            point.pose.orientation.z = math.sin(self.pose[2]/2)
            point.pose.orientation.w = math.cos(self.pose[2]/2)
            self.actual_path.header = point.header
            self.actual_path.poses.append(point)
            if len(self.actual_path.poses) > p['path_max_poses']:
                del self.actual_path.poses[0]
            self.path_publishers[1].publish(self.actual_path)

    def _publish(self, v, omega):
        if self.publisher is None:
            return
        msg = self.message_class()
        twist = msg.twist if self.message_class is TwistStamped else msg
        if self.message_class is TwistStamped:
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.p['base_frame']
        twist.linear.x, twist.angular.z = float(v), float(omega)
        self.publisher.publish(msg)

    def _fault(self, reason):
        if not self.done:
            self.fault_reason = reason
            self.get_logger().error(f'STOP (latched): {reason}')
        self.done = True
        self._publish(0.0, 0.0)

    def close(self):
        self.timer.cancel()
        self.watchdog.cancel()
        # Repeated zero commands allow DDS delivery before destroying the publisher.
        for _ in range(10):
            self._publish(0.0, 0.0)
            rclpy.spin_once(self, timeout_sec=0.02)
        if self.log_file:
            self.log_file.close()
            if self.approach_file:
                self.approach_file.close()
            self.log_path.with_suffix('.status.json').write_text(json.dumps({
                'samples': self.rows, 'fault': self.fault_reason,
                'completed': self.done and not self.fault_reason,
                'interrupted': self.stop_requested and not self.done,
                'zero_command_sent': self.publisher is not None,
                'phase': self.phase, 'approach_samples': self.approach_samples,
                'tracking_started': self.start_time is not None,
                'disturbance_recovery_enabled': self.recovery is not None,
                'reference_elapsed': self.recovery.reference_elapsed if self.recovery else (
                    0.0 if self.start_time is None else self.last_control-self.start_time-self.tracking_feedback_paused_seconds),
                'recovery_paused_seconds': self.recovery.paused_seconds if self.recovery else 0.0,
                'recovery_events': self.recovery.events if self.recovery else [],
                'hold_on_pose_deviation': self.p['hold_on_pose_deviation'],
                'rejoin_on_pose_deviation': self.p['rejoin_on_pose_deviation'],
                'completed_path_phase': self.recovery.completed_path_phase if self.recovery else None,
                'tracking_error_events': self.recovery.tracking_error_events if self.recovery else [],
                'path_recovery_metrics': self.recovery.recovery_metrics() if self.recovery else {},
                'timed_disturbance_enabled': self.p['timed_disturbance'],
                'timed_disturbance_fired': self.recovery.timed_fired if self.recovery else False,
                'pose_feedback': self.p['odom_topic'],
                'odometry_gap_recovery_enabled': self.p['resume_after_odom_gap'],
                'feedback_holds': self.feedback_holds,
                'feedback_paused_seconds': self.feedback_paused_seconds,
            }, indent=2))


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = TurtleBotController()
        def request_stop(signum, frame):
            node.stop_requested = True
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        while rclpy.ok() and not node.done and not node.stop_requested:
            rclpy.spin_once(node, timeout_sec=0.1)
        failed = bool(node.fault_reason)
    except (ValueError, OSError) as error:
        print(f'STA startup failed: {error}', flush=True)
        failed = True
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if node is not None and node.p['auto_export_results'] and node.log_path is not None:
            try:
                from .results_export import start_results_export
                result = start_results_export(node.log_path)
                print(f'Results export: {result["state"]}; {result["output"]}\n'
                      f'Export status/log: {result["output"]}/export_status.json and export.log', flush=True)
            except Exception as error:
                print(f'Results export could not start: {error}. Raw logs remain at {node.log_path}', flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
