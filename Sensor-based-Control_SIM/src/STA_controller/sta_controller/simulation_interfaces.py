"""Gazebo-only actuator/encoder adapter, independent truth logger and blower.

The STA controller has no subscription to truth or disturbance information.
SimulationController only publishes reference information after the unchanged
base controller update, allowing an independently timestamped evaluation.
"""
from collections import deque
import csv
import json
import math
import random
from pathlib import Path
import signal
import sys
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist, TransformStamped, PoseStamped, Point
from nav_msgs.msg import Odometry, Path as RosPath
from sensor_msgs.msg import JointState, Imu
from std_msgs.msg import Float64
from gazebo_msgs.srv import ApplyLinkWrench, LinkRequest, GetLinkProperties
from tf2_ros import TransformBroadcaster

from .simulation_model import Actuator, Encoder, ImuMeasurements, blower_wrench, rotate_vector
from .simulation_visualization import TruthDisplayFrame
from .turtlebot3_controller import TurtleBotController


def stamp_seconds(stamp):
    return stamp.sec+stamp.nanosec*1e-9


def split_time(seconds):
    return divmod(round(seconds*1_000_000_000), 1_000_000_000)


def bounded_wrench_hold(start, epoch, blower, requested):
    if blower.get('continuous_until_finish', False):return requested
    return max(0.,min(requested,epoch+blower['start']+blower['duration']-start))


def yaw(quaternion):
    q = quaternion
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def write_row(writer, values):
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError('Non-finite simulation telemetry')
    writer.writerow(values)


def clear_wrench_acknowledged(future):
    """LinkRequest has an empty response; completion acknowledges the clear."""
    return bool(future is not None and future.done() and future.exception() is None
                and future.result() is not None)


class ActuatorEncoder(Node):
    """Joint positions -> delayed encoder odometry; commands -> lagged motor targets.

    This class has no ground-truth subscriber. The odometry origin is always
    zero, independent of Gazebo world pose. Truth/odom alignment is offline only.
    """
    def __init__(self, metadata, output):
        super().__init__('phase2_actuator_encoder', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.metadata, self.output_dir = metadata, Path(output)
        self.p = metadata['physical']
        self.actuator = Actuator(self.p)
        self.encoder = Encoder(self.p, metadata['seed'])
        self.imu_samples = deque(maxlen=500)
        self.pending_joints = deque()
        self.imu_model = ImuMeasurements(self.p, metadata['seed'])
        self.imu_delivery = deque()
        self.last_sensor_stamp = None
        self.imu_file = None
        if self.p.get('imu_enabled', False):
            self.imu_file = (self.output_dir/'imu.csv').open('x', newline='', buffering=1)
            self.imu_writer = csv.writer(self.imu_file)
            self.imu_writer.writerow(['sim_time', 'sensor_yaw', 'measured_yaw', 'gyro_z', 'delivery_time', 'dropped'])
            self.create_subscription(Imu, '/imu', self.imu, qos_profile_sensor_data)
        self.motor_publisher = self.create_publisher(Twist, '/sim/drive_cmd', 1)
        self.odom_publisher = self.create_publisher(Odometry, '/odom', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, '/cmd_vel', self.command, 10)
        self.create_subscription(JointState, '/joint_states', self.joints, qos_profile_sensor_data)
        self.queue = deque()
        self.last_tick = None
        self.first_joint_time = None
        self.last_command_time = None
        self.last_command_wall = None
        self.command_input = (0.0, 0.0)
        self.joint_angles = (0.0, 0.0)
        self.warmup = metadata.get('warmup', 1.5)
        self.next_odom_time = None
        self.closed = False
        self.file = (self.output_dir/'actuator_encoder.csv').open('x', newline='', buffering=1)
        self.writer = csv.writer(self.file)
        self.writer.writerow(['sim_time', 'dt', 'command_v', 'command_w', 'target_v', 'target_w',
                              'lag_v', 'lag_w', 'drive_v', 'drive_w', 'left_angle', 'right_angle',
                              'encoder_x', 'encoder_y', 'encoder_theta', 'encoder_stamp'])
        self.timer = self.create_timer(0.01, self.tick)
        self.watchdog = self.create_timer(0.05, self.wall_watchdog,
                                         clock=Clock(clock_type=ClockType.STEADY_TIME))

    def command(self, msg):
        now = self.get_clock().now().nanoseconds*1e-9
        v, w = msg.linear.x, msg.angular.z
        if not all(math.isfinite(value) for value in (v, w)):
            self.stop_motor()
            raise ValueError('Invalid upstream command')
        self.command_input = v, w
        self.last_command_time, self.last_command_wall = now, time.monotonic()
        if v == 0.0 and w == 0.0:
            # An exact zero is the controller's startup/shutdown/emergency
            # command. Bypass model latency to preserve existing stop semantics.
            self.stop_motor()
        else:
            self.actuator.push(now, v, w)

    def stop_motor(self):
        self.actuator.queue.clear()
        self.actuator.target = self.actuator.output = (0.0, 0.0)
        self.motor_publisher.publish(Twist())

    def joints(self, msg):
        if self.closed:
            return
        if self.encoder.mode == 'wheel_imu':
            self.pending_joints.append(msg)
            self.drain_joints()
        else:
            self.integrate_joints(msg)

    def imu(self, msg):
        if self.closed or msg.header.frame_id != 'imu_link':
            return
        stamp = stamp_seconds(msg.header.stamp)
        q = msg.orientation
        if not all(math.isfinite(v) for v in (stamp, q.x, q.y, q.z, q.w)) or abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1)>1e-3:
            return
        raw = yaw(q)
        if self.last_sensor_stamp is not None and stamp <= self.last_sensor_stamp:
            return
        self.last_sensor_stamp = stamp
        measured, gyro, dropped = self.imu_model.measure(stamp, raw, msg.angular_velocity.z)
        if dropped:
            write_row(self.imu_writer, [stamp, raw, measured, gyro, -1, 1])
            return
        latency = self.p.get('imu_latency', 0)
        if latency == 0:
            self.accept_imu(stamp, raw, measured, gyro)
        else:
            self.imu_delivery.append((stamp+latency, stamp, raw, measured, gyro))

    def accept_imu(self, stamp, raw, measured, gyro):
        self.imu_samples.append((stamp, measured))
        now = self.get_clock().now().nanoseconds*1e-9
        write_row(self.imu_writer, [stamp, raw, measured, gyro, now, 0])
        self.drain_joints()

    def drain_joints(self):
        while self.pending_joints and len(self.imu_samples) >= 2:
            stamp = stamp_seconds(self.pending_joints[0].header.stamp)
            if stamp > self.imu_samples[-1][0]:
                break
            msg = self.pending_joints.popleft()
            if stamp < self.imu_samples[0][0]:
                continue
            while len(self.imu_samples) > 2 and self.imu_samples[1][0] <= stamp:
                self.imu_samples.popleft()
            (t0, y0), (t1, y1) = self.imu_samples[0], self.imu_samples[1]
            if not t0 <= stamp <= t1 or t1-t0 > .05:
                continue
            delta = math.atan2(math.sin(y1-y0), math.cos(y1-y0))
            self.integrate_joints(msg, y0+(stamp-t0)/(t1-t0)*delta)
        if len(self.pending_joints)>100:
            self.stop_motor()
            (self.output_dir/'interface_fault.json').write_text(json.dumps({'reason': 'missing or stale IMU'}))
            self.pending_joints.clear()

    def integrate_joints(self, msg, imu_yaw=None):
        if self.closed:
            return
        stamp = stamp_seconds(msg.header.stamp)
        if not msg.position or len(msg.name) != len(msg.position):
            return
        positions = dict(zip(msg.name, msg.position))
        if not {'wheel_left_joint', 'wheel_right_joint'} <= positions.keys():
            return
        self.joint_angles = positions['wheel_left_joint'], positions['wheel_right_joint']
        if self.first_joint_time is None:
            self.first_joint_time = stamp
        if stamp-self.first_joint_time < self.warmup:
            return  # Let the body settle before defining encoder zero.
        if self.encoder.last is not None and stamp <= self.encoder.last[0]:
            return
        pose, velocity = self.encoder.update(stamp, *self.joint_angles, imu_yaw=imu_yaw)
        if self.encoder.origin_time == stamp:
            (self.output_dir/'encoder_origin.json').write_text(json.dumps({
                'sim_time': stamp, 'odom_pose': [0, 0, 0],
                'source': 'joint positions and IMU orientation' if self.encoder.mode == 'wheel_imu' else 'joint positions only',
                'ticks_per_revolution': self.p['encoder_ticks']}, indent=2))
        msg = Odometry()
        msg.header.frame_id, msg.child_frame_id = 'odom', 'base_footprint'
        msg.header.stamp.sec, msg.header.stamp.nanosec = split_time(stamp)
        msg.pose.pose.position.x, msg.pose.pose.position.y = pose[:2]
        msg.pose.pose.orientation.z = math.sin(pose[2]/2)
        msg.pose.pose.orientation.w = math.cos(pose[2]/2)
        msg.twist.twist.linear.x, msg.twist.twist.angular.z = velocity
        # Quantization/noise covariance is an illustrative local increment
        # covariance; it is not a calibrated accumulated filter covariance.
        msg.pose.covariance[0] = msg.pose.covariance[7] = 1e-6
        msg.pose.covariance[35] = 1e-5
        self.queue.append((stamp+self.p['odometry_delay'], msg))

    def wall_watchdog(self):
        if self.last_command_wall is not None and time.monotonic()-self.last_command_wall > 1.0:
            self.stop_motor()

    def tick(self):
        now = self.get_clock().now().nanoseconds*1e-9
        while self.imu_delivery and self.imu_delivery[0][0] <= now:
            _, stamp, raw, measured, gyro = self.imu_delivery.popleft()
            self.accept_imu(stamp, raw, measured, gyro)
        if self.last_tick is None:
            self.last_tick = now
            return
        dt, self.last_tick = now-self.last_tick, now
        if dt <= 0:
            return
        if dt > 0.1:
            self.stop_motor()
            (self.output_dir/'interface_fault.json').write_text(json.dumps({'reason': 'actuator timing', 'dt': dt}))
            return
        probe = self.metadata.get('probe', {})
        if probe.get('mode') == 'motor' and self.encoder.origin_time is not None:
            elapsed = now-self.encoder.origin_time
            command = Twist()
            if probe['start'] <= elapsed < probe['start']+probe['duration']:
                command.linear.x = probe['command_v']
            self.command(command)
        if self.last_command_time is not None and now-self.last_command_time > 0.25:
            self.stop_motor()
        v, w = self.actuator.update(now, dt)
        motor = Twist(); motor.linear.x, motor.angular.z = v, w
        self.motor_publisher.publish(motor)
        # Publish the latest *available* sample at 30 Hz, with its original
        # timestamp. Delays are never hidden by re-stamping at delivery time.
        if self.next_odom_time is None or now >= self.next_odom_time:
            latest = None
            while self.queue and self.queue[0][0] <= now:
                _, latest = self.queue.popleft()
            if latest is not None:
                if self.next_odom_time is None:
                    self.next_odom_time = now+1/30
                else:
                    self.next_odom_time += 1/30
                    while self.next_odom_time <= now:
                        self.next_odom_time += 1/30
                self.odom_publisher.publish(latest)
                transform = TransformStamped()
                transform.header = latest.header
                transform.child_frame_id = 'base_footprint'
                transform.transform.translation.x = latest.pose.pose.position.x
                transform.transform.translation.y = latest.pose.pose.position.y
                transform.transform.rotation = latest.pose.pose.orientation
                self.tf.sendTransform(transform)
        write_row(self.writer, [now, dt, *self.command_input, *self.actuator.target,
                               *self.actuator.output, v, w, *self.joint_angles,
                               *self.encoder.pose, self.encoder.last[0] if self.encoder.last else 0])

    def close(self):
        if not self.closed:
            self.timer.cancel(); self.watchdog.cancel(); self.stop_motor()
            self.file.close(); self.closed = True
            if self.imu_file is not None:
                self.imu_file.close()


class TruthAndBlower(Node):
    """Independent truth logging/display, blower geometry and stop guard."""
    def __init__(self, metadata, output):
        super().__init__('phase2_truth_and_blower', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.metadata, self.output_dir = metadata, Path(output)
        self.blower = metadata['physical']['blower']
        self.epoch = None
        self.truth = None
        self.closed = False
        self.wrench_pending = None
        self.close_clear_future = None
        self.accepted, self.rejected = 0, 0
        self.last_force = (0.0,)*6
        self.wrench_hold_seconds = metadata.get('wrench_hold_seconds', .055)
        self.marker_publisher = None
        self.truth_path_publisher = None
        self.display_frame = TruthDisplayFrame()
        self.force_reported_on = False
        self.slip_observer = None
        if metadata.get('slip_diagnostics'):
            from .slip_diagnostics import SlipObserver
            self.slip_observer = SlipObserver(self, metadata, self.output_dir, self.display_frame)
        self.display_reference_frame=metadata.get('controller_parameters',{}).get('odom_frame','odom')
        self.display_path = RosPath()
        self.display_path.header.frame_id = self.display_reference_frame
        self.last_display_stamp = float('-inf')
        self.last_path_stamp = float('-inf')
        if metadata.get('experiment') == 'continuous_forward_recovery':
            from visualization_msgs.msg import Marker
            self.marker_publisher = self.create_publisher(Marker, '/sim/disturbance_marker', 10)
            self.truth_path_publisher = self.create_publisher(RosPath, '/sim/truth_path',
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE))
            self.truth_pose_publisher = self.create_publisher(Odometry, '/sim/truth_odom', 10)
        self.create_subscription(Odometry, '/sim/ground_truth', self.ground_truth, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/sim/reference', self.reference, 10)
        self.create_subscription(Float64, '/sim/reference_epoch', self.reference_epoch,
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                            reliability=ReliabilityPolicy.RELIABLE))
        self.wrench = self.create_client(ApplyLinkWrench, '/apply_link_wrench')
        self.clear = self.create_client(LinkRequest, '/clear_link_wrenches')
        self.properties = self.create_client(GetLinkProperties, '/get_link_properties')
        self.property_requests_started = False
        self.engine_properties = {}
        self.truth_file = (self.output_dir/'ground_truth.csv').open('x', newline='', buffering=1)
        self.truth_writer = csv.writer(self.truth_file)
        self.truth_writer.writerow(['sim_time', 'x_world', 'y_world', 'z_world', 'qx', 'qy', 'qz', 'qw',
                                   'theta_world', 'vx_world', 'vy_world', 'vz_world', 'omega_world',
                                   'roll', 'pitch'])
        self.force_file = (self.output_dir/'blower.csv').open('x', newline='', buffering=1)
        self.force_writer = csv.writer(self.force_file)
        self.force_writer.writerow(['request_time', 'start_time', 'duration', 'fx_world', 'fy_world',
                                   'fz_world', 'tx_world', 'ty_world', 'tz_world', 'accepted'])
        self.reference_file = (self.output_dir/'reference.csv').open('x', newline='', buffering=1)
        self.reference_writer = csv.writer(self.reference_file)
        self.reference_writer.writerow(['sim_time', 'x', 'y', 'theta', 'v', 'omega'])
        self.timer = self.create_timer(0.05, self.tick)

    def reference(self, msg):
        if self.closed:
            return
        stamp = stamp_seconds(msg.header.stamp)
        pose, twist = msg.pose.pose, msg.twist.twist
        write_row(self.reference_writer, [stamp, pose.position.x, pose.position.y, yaw(pose.orientation),
                                         twist.linear.x, twist.angular.z])

    def reference_epoch(self, msg):
        if self.closed or self.metadata.get('probe'):
            return
        self.epoch = msg.data
        (self.output_dir/'reference_epoch.json').write_text(json.dumps({'sim_time':self.epoch,
            'source':'controller start time on transient-local telemetry topic'},indent=2))

    def ground_truth(self, msg):
        if self.closed:
            return
        if msg.header.frame_id != 'world':
            raise ValueError(f'Ground truth must be world-framed, got {msg.header.frame_id}')
        self.truth = msg
        if self.metadata.get('probe') and self.epoch is None:
            self.epoch = stamp_seconds(msg.header.stamp)
        q, p, v, w = msg.pose.pose.orientation, msg.pose.pose.position, msg.twist.twist.linear, msg.twist.twist.angular
        roll = math.atan2(2*(q.w*q.x+q.y*q.z), 1-2*(q.x*q.x+q.y*q.y))
        pitch = math.asin(max(-1, min(1, 2*(q.w*q.y-q.z*q.x))))
        write_row(self.truth_writer, [stamp_seconds(msg.header.stamp), p.x, p.y, p.z,
                                     q.x, q.y, q.z, q.w, yaw(q), v.x, v.y, v.z, w.z, roll, pitch])
        if self.truth_path_publisher is not None:
            self.publish_truth_display(msg)
        if self.slip_observer is not None:
            self.slip_observer.update(msg, self.epoch, self.last_force, self.accepted)
        if ((abs(roll) > 0.65 or abs(pitch) > 0.65 or math.hypot(p.x, p.y) > 3.0)
                and not (self.output_dir/'safety_abort.json').exists()):
            (self.output_dir/'safety_abort.json').write_text(json.dumps({
                'reason': 'ground-truth safety guard: tilt or workspace boundary',
                'sim_time': stamp_seconds(msg.header.stamp), 'roll': roll, 'pitch': pitch,
                'x': p.x, 'y': p.y}, indent=2))

    def publish_truth_display(self, msg):
        """Independent actual path, aligned only once at encoder initialization."""
        stamp = stamp_seconds(msg.header.stamp)
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        frame = self.display_frame
        frame.append(stamp, p.x, p.y, yaw(q))
        if frame.origin is None:
            origin_file = self.output_dir/'encoder_origin.json'
            try:
                origin_time = json.loads(origin_file.read_text())['sim_time']
            except (FileNotFoundError, json.JSONDecodeError):
                return
            if not frame.align_origin(origin_time):
                return
        if stamp-self.last_display_stamp < .04:
            return
        self.last_display_stamp = stamp
        xyz, quat = frame.pose((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
        pose = PoseStamped()
        pose.header.frame_id, pose.header.stamp = self.display_reference_frame, msg.header.stamp
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = xyz
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = quat
        self.display_path.header.stamp = msg.header.stamp
        self.display_path.poses.append(pose)
        if len(self.display_path.poses) > 4000:
            del self.display_path.poses[0]
        odometry = Odometry()
        odometry.header, odometry.pose.pose = pose.header, pose.pose
        self.truth_pose_publisher.publish(odometry)
        if stamp-self.last_path_stamp >= .2:
            self.truth_path_publisher.publish(self.display_path)
            self.last_path_stamp = stamp

    def tick(self):
        if self.marker_publisher is not None:
            self.publish_disturbance_marker(self.get_clock().now().nanoseconds*1e-9)
        if self.truth is not None and not self.property_requests_started and self.properties.service_is_ready():
            self.property_requests_started = True
            for name in ('base_footprint', 'base_link', 'imu_link', 'base_scan',
                         'wheel_left_link', 'wheel_right_link', 'caster_back_link'):
                request = GetLinkProperties.Request(); request.link_name = 'burger::'+name
                future = self.properties.call_async(request)
                def save_property(result, link=name):
                    response = result.result()
                    self.engine_properties[link] = {
                        key: getattr(response, key) for key in
                        ('success', 'mass', 'ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz', 'gravity_mode')}
                    (self.output_dir/'engine_link_properties.json').write_text(json.dumps(self.engine_properties, indent=2))
                future.add_done_callback(save_property)
        if self.truth is None or self.epoch is None or not self.blower['enabled']:
            return
        now = self.get_clock().now().nanoseconds*1e-9
        if self.wrench_pending is not None and not self.wrench_pending.done():
            return  # Never build an unbounded service queue.
        q, p = self.truth.pose.pose.orientation, self.truth.pose.pose.position
        force = blower_wrench(self.blower, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w), now-self.epoch)
        if not any(force):
            if any(self.last_force) and self.clear.service_is_ready():
                self.request_force_clear('scheduled_end')
            self.last_force = force
            return
        if not self.wrench.service_is_ready():
            (self.output_dir/'interface_fault.json').write_text(json.dumps({'reason': 'wrench service unavailable'}))
            return
        request = ApplyLinkWrench.Request()
        request.link_name, request.reference_frame = 'burger::base_link', 'world'
        # The installed plugin adds reference_point x force directly. Leave it
        # zero and supply the COM moment explicitly to avoid double counting.
        request.wrench.force.x, request.wrench.force.y, request.wrench.force.z = force[:3]
        request.wrench.torque.x, request.wrench.torque.y, request.wrench.torque.z = force[3:]
        start = now+0.002
        request.start_time.sec, request.start_time.nanosec = split_time(start)
        hold = bounded_wrench_hold(start,self.epoch,self.blower,self.wrench_hold_seconds)
        if hold <= 0:
            self.request_force_clear('scheduled_end')
            self.last_force = (0.,)*6
            return
        request.duration.sec, request.duration.nanosec = split_time(hold)
        future = self.wrench.call_async(request)
        self.wrench_pending = future
        def completed(result):
            response = result.result()
            success = bool(response and response.success)
            self.accepted += int(success); self.rejected += int(not success)
            if not self.closed:
                write_row(self.force_writer, [now, start, hold, *force, int(success)])
            if success and not self.force_reported_on:
                self.force_reported_on = True
                strength=math.sqrt(sum(v*v for v in force[:3]))
                self.get_logger().info(f'BLOWER ON: {strength:g} N | tracking window {self.blower["start"]:g}–{self.blower["start"]+self.blower["duration"]:g} s')
                self.force_event('on_accepted', force_n=strength, tracking_time=now-self.epoch)
        future.add_done_callback(completed)
        # Gazebo force-system SetForce/SetTorque overwrites overlapping tasks;
        # overlap does not sum magnitudes. Clear all tasks at the scheduled end.
        self.last_force = force

    def force_event(self, event, **values):
        with (self.output_dir/'blower_events.jsonl').open('a') as file:
            file.write(json.dumps(dict(event=event, sim_time=self.get_clock().now().nanoseconds*1e-9, **values))+'\n')

    def request_force_clear(self, reason):
        request=LinkRequest.Request(); request.link_name='burger::base_link'
        self.force_event('clear_requested', reason=reason)
        future=self.clear.call_async(request)
        def completed(result):
            success=clear_wrench_acknowledged(result)
            self.force_event('clear_completed', reason=reason, success=success)
            if success and self.slip_observer is not None:self.slip_observer.confirmed_clear()
            if success and self.force_reported_on:
                self.get_logger().info(f'BLOWER OFF: force cleared ({reason})')
                self.force_reported_on=False
            if not success:
                (self.output_dir/'interface_fault.json').write_text(json.dumps({'reason':'force clearing rejected'}))
        future.add_done_callback(completed)
        return future

    def publish_disturbance_marker(self, now, trial_ended=False):
        """Read-only RViz label: tracking clock and the scheduled physical wrench."""
        from visualization_msgs.msg import Marker
        marker = Marker()
        marker.header.frame_id = getattr(self,'display_reference_frame','odom')
        marker.header.stamp.sec, marker.header.stamp.nanosec = split_time(now)
        marker.ns, marker.id = 'gazebo_disturbance', 0
        marker.type, marker.action = Marker.TEXT_VIEW_FACING, Marker.ADD
        p = self.metadata.get('controller_parameters', {})
        marker.pose.position.x = p.get('start_x', .5)
        marker.pose.position.y = p.get('start_y', .5)+1.18
        marker.pose.position.z = .15
        marker.pose.orientation.w = 1.
        marker.scale.z = .035
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = .6, .8, 1., 1.
        if self.epoch is None:
            marker.text = ('TRIAL ENDED before tracking' if trial_ended else
                f'Approaching reference start\nDisturbance scheduled at tracking {self.blower["start"]:g} s')
        else:
            elapsed = now-self.epoch
            force = (0.,)*6
            if self.truth is not None and not trial_ended:
                q, position = self.truth.pose.pose.orientation, self.truth.pose.pose.position
                force = blower_wrench(self.blower, (position.x, position.y, position.z),
                                     (q.x, q.y, q.z, q.w), elapsed)
            if trial_ended:
                state = 'TRIAL ENDED (force cleared)'
                marker.color.r, marker.color.g, marker.color.b = .9, .4, .4
            elif any(force):
                state = 'DISTURBANCE ON (scheduled)'
                marker.color.r, marker.color.g, marker.color.b = 1., .65, .1
            else:
                state = 'DISTURBANCE OFF'
            marker.text = (f't = {elapsed:.2f} s | {state}\n'
                           f'Force = {math.sqrt(sum(v*v for v in force[:3])):.3g} N\n'
                           f'Yaw torque = {force[5]:g} N m')
        if self.metadata.get('blower_model', {}).get('force_basis') == 'unmeasured_assumed_capture_fraction':
            marker.text += '\nAssumed point load (unmeasured)'
        elif self.blower.get('load_model') == 'mesh_jet':
            marker.text += '\nCAD / jet drag estimate (uncalibrated)'
            marker.text += f'\nsource rating {self.blower["force"]:g} N'
        if self.metadata.get('blower_model', {}).get('force_basis','').startswith('numerical_prescribed'):
            marker.text += '\nPRESCRIBED numerical load; not measured Makita output'
        marker.text += '\nFeedback: wheel / IMU'
        marker.text += f' | {self.accepted} requests'
        if self.truth is not None:
            q = self.truth.pose.pose.orientation
            roll = math.atan2(2*(q.w*q.x+q.y*q.z), 1-2*(q.x*q.x+q.y*q.y))
            pitch = math.asin(max(-1., min(1., 2*(q.w*q.y-q.z*q.x))))
            marker.text += f'\ntilt: {math.degrees(roll):.1f}/{math.degrees(pitch):.1f} deg'
            if max(abs(roll), abs(pitch)) > .65:
                marker.text += '\nTILT GUARD: trial stopped' if trial_ended else '\nTILT GUARD: trial will stop'
            elif math.hypot(self.truth.pose.pose.position.x, self.truth.pose.pose.position.y) > 3.:
                marker.text += '\nWORKSPACE GUARD: trial stopped' if trial_ended else '\nWORKSPACE GUARD: trial will stop'
        self.marker_publisher.publish(marker)
        if trial_ended:
            arrow = Marker()
            arrow.header = marker.header
            arrow.ns, arrow.id, arrow.action = 'gazebo_disturbance', 1, Marker.DELETE
            self.marker_publisher.publish(arrow)
        elif (self.truth is not None and getattr(self, 'display_frame', None) is not None
                and self.display_frame.origin is not None):
            self.publish_force_arrow(now)

    def publish_force_arrow(self, now):
        """Arrow follows the physical robot, never the wheel-odometry position."""
        from visualization_msgs.msg import Marker
        marker = Marker()
        marker.header.frame_id = getattr(self,'display_reference_frame','odom')
        marker.header.stamp.sec, marker.header.stamp.nanosec = split_time(now)
        marker.ns, marker.id = 'gazebo_disturbance', 1
        marker.type, marker.action = Marker.ARROW, Marker.ADD
        marker.pose.orientation.w = 1.
        q, p = self.truth.pose.pose.orientation, self.truth.pose.pose.position
        force = (0.,)*6 if self.epoch is None else blower_wrench(self.blower,
            (p.x,p.y,p.z), (q.x,q.y,q.z,q.w), now-self.epoch)
        norm = math.sqrt(sum(v*v for v in force[:3]))
        if norm:
            position=(p.x,p.y,p.z)
            if self.blower.get('load_model')=='mesh_jet':
                from .mesh_jet import jet_force_and_centroid
                _,centroid=jet_force_and_centroid(self.blower,(q.x,q.y,q.z,q.w))
                offset=rotate_vector(centroid,(q.x,q.y,q.z,q.w))
                position=tuple(position[i]+offset[i] for i in range(3))
            xyz, _ = self.display_frame.pose(position, (q.x,q.y,q.z,q.w))
            fx, fy, fz = self.display_frame.vector(force[:3])
            # Display length = 0.035 m/N; text reports the actual prescribed N.
            marker.points = [Point(x=xyz[0], y=xyz[1], z=xyz[2]+.1),
                Point(x=xyz[0]+.035*fx, y=xyz[1]+.035*fy, z=xyz[2]+.1+.035*fz)]
        else:
            marker.action = Marker.DELETE
        marker.scale.x, marker.scale.y, marker.scale.z = .018, .045, .06
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1., .65, .1, 1.
        self.marker_publisher.publish(marker)

    def close(self):
        if not self.closed:
            self.timer.cancel()
            if self.marker_publisher is not None:
                self.publish_disturbance_marker(self.get_clock().now().nanoseconds*1e-9, trial_ended=True)
                self.truth_path_publisher.publish(self.display_path)
                (self.output_dir/'visualization_summary.json').write_text(json.dumps({
                    'world_to_odom_origin': self.display_frame.origin,
                    'actual_path_points': len(self.display_path.poses),
                    'truth_path_topic': '/sim/truth_path', 'truth_pose_topic': '/sim/truth_odom',
                    'truth_used_for_controller_feedback': False}, indent=2))
            if self.clear.service_is_ready():
                self.close_clear_future = self.request_force_clear('shutdown_or_inspection')
            (self.output_dir/'blower_status.json').write_text(json.dumps({
                'accepted_requests': self.accepted, 'rejected_requests': self.rejected,
                'enabled': self.blower['enabled'], 'service': '/apply_link_wrench',
                'reference_frame': 'world', 'link': 'burger::base_link'}, indent=2))
            if self.slip_observer is not None:self.slip_observer.close()
            self.truth_file.close(); self.force_file.close(); self.reference_file.close()
            self.closed = True


class SimulationController(TurtleBotController):
    """Unchanged controller calculations; only add reference-state telemetry."""
    def __init__(self):
        super().__init__()
        self.reference_publisher = self.create_publisher(Odometry, '/sim/reference', 10)
        self.epoch_publisher = self.create_publisher(Float64,'/sim/reference_epoch',
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE))
        self.epoch_published = False

    def _control_impl(self):
        previous = self.last_control
        super()._control_impl()
        if self.start_time is not None and not self.epoch_published:
            self.epoch_publisher.publish(Float64(data=self.start_time))
            self.epoch_published = True
        if self.start_time is not None and self.last_control != previous and not self.done:
            # Publish exactly the target used by control, including moving
            # capture/progress changes and start/end ramps.
            ref = self.current_reference
            if ref is None:
                return
            msg = Odometry()
            msg.header.frame_id, msg.child_frame_id = 'odom', 'reference'
            stamp = self.last_control
            msg.header.stamp.sec, msg.header.stamp.nanosec = split_time(stamp)
            msg.pose.pose.position.x, msg.pose.pose.position.y = ref.x, ref.y
            msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(ref.theta/2), math.cos(ref.theta/2)
            msg.twist.twist.linear.x, msg.twist.twist.angular.z = ref.v, ref.omega
            self.reference_publisher.publish(msg)


def controller_main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    failed = False
    try:
        node = SimulationController()
        def stop(signum, frame):
            node.stop_requested = True
        signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
        inspection_request = Path(node.p['output_directory']).expanduser()/'inspection_request.json'
        while rclpy.ok() and not node.done and not node.stop_requested:
            rclpy.spin_once(node, timeout_sec=0.1)
            if inspection_request.exists():
                node.stop_requested = True
        failed = bool(node.fault_reason)
    finally:
        if node:
            node.close(); node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
    if failed: raise SystemExit(1)


def interfaces_main(args=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parsed = parser.parse_args(rclpy.utilities.remove_ros_args(args=sys.argv)[1:] if args is None else args)
    metadata = json.loads(parsed.scenario.read_text())
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    stop = False
    def request_stop(signum, frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, request_stop); signal.signal(signal.SIGTERM, request_stop)
    nodes = [ActuatorEncoder(metadata, parsed.output), TruthAndBlower(metadata, parsed.output)]
    executor = SingleThreadedExecutor()
    for node in nodes: executor.add_node(node)
    inspecting = False
    inspection_request = parsed.output/'inspection_request.json'
    try:
        while rclpy.ok() and not stop:
            executor.spin_once(timeout_sec=0.05)
            if not inspecting and inspection_request.exists():
                # The experiment has ended in failure. Retain only read-only
                # publishers while Gazebo is paused for visual inspection.
                for node in nodes: node.close()
                for _ in range(5): executor.spin_once(timeout_sec=0.02)
                observer = nodes[-1]
                deadline = time.monotonic()+2.
                future = observer.close_clear_future
                while future is not None and not future.done() and time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=.02)
                cleared = clear_wrench_acknowledged(future)
                if not cleared:
                    (parsed.output/'inspection_failed.json').write_text(json.dumps({
                        'reason': 'Could not confirm external-force clearing'}))
                    stop = True
                    continue
                def inspection_status():
                    if observer.marker_publisher is not None:
                        observer.publish_disturbance_marker(observer.get_clock().now().nanoseconds*1e-9,
                                                            trial_ended=True)
                        observer.truth_path_publisher.publish(observer.display_path)
                observer.create_timer(.5, inspection_status, clock=Clock(clock_type=ClockType.STEADY_TIME))
                inspecting = True
                (parsed.output/'inspection_ready.json').write_text(json.dumps({
                    'experiment_ended': True, 'motor_zero_sent': True,
                    'force_clear_confirmed': True, 'telemetry_files_closed': True,
                    'read_only_visualization_retained': True}, indent=2))
    finally:
        for node in nodes: node.close()
        for _ in range(5): executor.spin_once(timeout_sec=0.02)
        for node in nodes: node.destroy_node()
        executor.shutdown()
        if rclpy.ok(): rclpy.shutdown()
