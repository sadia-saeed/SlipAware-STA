"""RF2O frame/scan adapter. No scan matching, fusion, or truth subscription.

RF2O assumes angles symmetric about zero. Preserve the measured rays, recenter
angles, and rotate a fixed RF2O scan frame by the original scan midpoint.
Only the first timestamp-matched wheel pose sets an immutable frame alignment.
"""
import argparse
from collections import deque
from copy import deepcopy
import json
import math
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster
import yaml


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def angle(q):
    n = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
    if not math.isfinite(n) or abs(n-1.) > .05:
        raise ValueError('invalid orientation quaternion')
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def aligned_pose(pose, origin, anchor):
    """Fixed SE(2) frame change; encoder motion is never integrated."""
    a = wrap(anchor[2]-origin[2]); c, s = math.cos(a), math.sin(a)
    dx, dy = pose[0]-origin[0], pose[1]-origin[1]
    return anchor[0]+c*dx-s*dy, anchor[1]+s*dx+c*dy, wrap(pose[2]+a)


def motion_valid(previous, current, dt, cfg):
    return (dt > 0 and math.hypot(current[0]-previous[0], current[1]-previous[1])/dt
            <= cfg['max_translation_speed'] and
            abs(wrap(current[2]-previous[2]))/dt <= cfg['max_rotation_speed'])


class LidarOdometry(Node):
    def __init__(self, cfg, output, mount, use_sim_time=True):
        super().__init__('sta_lidar_odometry', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=use_sim_time)])
        self.cfg, self.output = cfg, Path(output)
        self.wheels = deque(maxlen=200)
        self.scan_times = deque(maxlen=100)
        self.scan_time = self.odom_time = None
        self.scan_geometry = None
        self.origin = self.anchor = self.previous = None
        self.failed = False
        self.mount = mount
        self.simulation = use_sim_time
        self.static = StaticTransformBroadcaster(self)
        self.scan_pub = self.create_publisher(LaserScan, cfg['rf2o_scan_topic'], qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, cfg['odom_topic'], 10)
        self.create_subscription(LaserScan, cfg['scan_topic'], self.scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, cfg['raw_odom_topic'], self.odometry, 10)
        self.create_subscription(Odometry, cfg['wheel_odom_topic'], self.wheel, qos_profile_sensor_data)
        self.create_timer(.02, self.watchdog)

    def fail(self, reason):
        if self.failed:
            return
        self.failed = True
        (self.output/'lidar_fault.json').write_text(json.dumps({'reason':reason,
            'sim_time':self.get_clock().now().nanoseconds*1e-9}))
        self.get_logger().error(reason)
        # Explicit invalid estimate invokes the existing controller's zero/fault
        # path immediately. Output then stays silent; never fall back to wheels.
        msg = Odometry(); msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id, msg.child_frame_id = self.cfg['odom_frame'], self.cfg['base_frame']
        msg.pose.pose.position.x = float('nan')
        self.odom_pub.publish(msg)

    def wheel(self, msg):
        if self.anchor is not None:
            return
        p = msg.pose.pose.position
        try:
            self.wheels.append((seconds(msg.header.stamp), (p.x,p.y,angle(msg.pose.pose.orientation))))
        except ValueError:
            pass

    def scan(self, msg):
        if self.failed:
            return
        t = seconds(msg.header.stamp)
        now = self.get_clock().now().nanoseconds*1e-9
        good = [math.isfinite(r) and msg.range_min <= r <= msg.range_max for r in msg.ranges]
        if (msg.header.frame_id != self.cfg['scan_frame'] or len(msg.ranges) < 64 or
            not math.isfinite(msg.angle_increment) or msg.angle_increment <= 0 or
            not all(math.isfinite(v) for v in (msg.angle_min,msg.angle_max,msg.range_min,msg.range_max)) or
            msg.range_max <= msg.range_min or sum(good) < self.cfg['min_valid_beams'] or
            now-t > self.cfg['scan_timeout'] or t-now > .05):
            self.fail('Invalid, insufficient, or stale LaserScan'); return
        if self.scan_time is not None and t <= self.scan_time:
            if t < self.scan_time:
                self.fail('LaserScan timestamp moved backwards')
            return
        self.scan_time = t
        geometry = (len(msg.ranges),msg.angle_min,msg.angle_max,msg.angle_increment)
        if self.scan_geometry is None:
            self.scan_geometry = geometry
            mid = (msg.angle_min+msg.angle_max)/2
            transforms = []
            frames=[(self.cfg['scan_frame'],self.cfg['rf2o_scan_frame'],(0.,0.,0.),mid)]
            if self.simulation:
                frames.extend([(self.cfg['base_frame'],self.cfg['scan_frame'],self.mount,0.),
                               (self.cfg['base_frame'],'imu_link',(0.,0.,0.),0.)])
            for parent, child, xyz, yaw in frames:
                tf = TransformStamped(); tf.header.stamp = msg.header.stamp
                tf.header.frame_id, tf.child_frame_id = parent, child
                tf.transform.translation.x,tf.transform.translation.y,tf.transform.translation.z = xyz
                tf.transform.rotation.z,tf.transform.rotation.w = math.sin(yaw/2),math.cos(yaw/2)
                transforms.append(tf)
            self.static.sendTransform(transforms)
            # Give RF2O's TF listener one scan interval before forwarding.
            return
        if geometry != self.scan_geometry:
            self.fail('LaserScan geometry changed; RF2O must be restarted'); return
        if not self.wheels and self.anchor is None:
            return  # Do not initialize before the existing encoder zeroing.
        adapted = deepcopy(msg)
        mid = (msg.angle_min+msg.angle_max)/2
        adapted.angle_min -= mid; adapted.angle_max -= mid
        adapted.header.frame_id = self.cfg['rf2o_scan_frame']
        adapted.ranges = [r if ok else 0. for r,ok in zip(msg.ranges,good)]
        self.scan_times.append(t)
        self.scan_pub.publish(adapted)

    def odometry(self, msg):
        if self.failed:
            return
        t = seconds(msg.header.stamp)
        if self.odom_time is not None and t <= self.odom_time:
            return
        try:
            p = msg.pose.pose.position; pose = (p.x,p.y,angle(msg.pose.pose.orientation))
            now = self.get_clock().now().nanoseconds*1e-9
            if (not all(math.isfinite(v) for v in pose) or
                msg.header.frame_id != 'rf2o_odom' or msg.child_frame_id != self.cfg['base_frame'] or
                not any(abs(t-s) < 1e-6 for s in self.scan_times) or
                now-t > self.cfg['scan_timeout'] or t-now > .05):
                raise ValueError('RF2O returned invalid frames, pose, or scan timestamp')
            if self.origin is None:
                # Wait until a wheel sample brackets this scan; no moving frame.
                candidates = [row for row in self.wheels if abs(row[0]-t) <= .05]
                if not candidates:
                    return
                anchor_time, self.anchor = min(candidates,key=lambda row:abs(row[0]-t))
                self.origin = pose
                (self.output/'lidar_alignment.json').write_text(json.dumps({
                    'scan_time':t,'wheel_anchor_time':anchor_time,'raw_origin':pose,
                    'anchor':self.anchor,'source':'one initial wheel/IMU pose; immutable SE2 transform',
                    'sensor_mount_xyz':self.mount,'scan_midpoint':sum(self.scan_geometry[1:3])/2},indent=2))
                self.wheels.clear()
            result = aligned_pose(pose,self.origin,self.anchor)
            dt = 0. if self.odom_time is None else t-self.odom_time
            if self.previous is not None and not motion_valid(self.previous,result,dt,self.cfg):
                raise ValueError('RF2O pose jump exceeds configured physical validity bounds')
            out = Odometry(); out.header = deepcopy(msg.header)
            out.header.frame_id, out.child_frame_id = self.cfg['odom_frame'],self.cfg['base_frame']
            out.pose.pose.position.x,out.pose.pose.position.y = result[:2]
            out.pose.pose.orientation.z,out.pose.pose.orientation.w = math.sin(result[2]/2),math.cos(result[2]/2)
            # Base-center twist from LiDAR poses, including the mounting lever arm.
            if self.previous is not None:
                dx,dy = (result[i]-self.previous[i] for i in (0,1))
                a = self.previous[2]+wrap(result[2]-self.previous[2])/2
                out.twist.twist.linear.x = (math.cos(a)*dx+math.sin(a)*dy)/dt
                out.twist.twist.linear.y = (-math.sin(a)*dx+math.cos(a)*dy)/dt
                out.twist.twist.angular.z = wrap(result[2]-self.previous[2])/dt
            self.odom_time,self.previous = t,result
            self.odom_pub.publish(out)
            (self.output/'lidar_ready.json').write_text(json.dumps({'scan_time':t}))
        except ValueError as error:
            self.fail(str(error))

    def watchdog(self):
        if self.origin is None or self.failed:
            return
        now = self.get_clock().now().nanoseconds*1e-9
        if self.scan_time is None or now-self.scan_time > self.cfg['scan_timeout']:
            self.fail('LaserScan stream stale; localization latched stopped')
        elif now-self.odom_time > self.cfg['scan_timeout']:
            self.fail('RF2O output stale; localization latched stopped')


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--mount',nargs=3,type=float)
    parser.add_argument('--hardware',action='store_true')
    opts, ros_args = parser.parse_known_args(args)
    rclpy.init(args=ros_args)
    if not opts.hardware and opts.mount is None:parser.error('Simulation requires the SDF sensor mounting pose')
    node = LidarOdometry(yaml.safe_load(Path(opts.config).read_text()),opts.output,opts.mount,not opts.hardware)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
