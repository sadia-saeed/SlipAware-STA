"""Virtual-clock ROS adapter tests on isolated topics, with a synthetic plant."""
import json
import math
import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('STA_ROS_TESTS') != '1',
                                reason='Opt-in isolated ROS adapter tests')


@pytest.fixture
def acquisition_node(monkeypatch, tmp_path, request):
    import rclpy
    from nav_msgs.msg import Odometry
    from sta_controller.turtlebot3_controller import DEFAULTS, TurtleBotController
    rclpy.init()
    settings = dict(go_to_start=True, check_robot_connection=False, command_type='twist',
                           start_x=1., start_y=1., start_yaw=0.,
                           publish_paths=True, enable_logging=True, output_directory=str(tmp_path),
                           cmd_vel_topic='/sta_start_test/cmd', odom_topic='/sta_start_test/odom',
                           experiment_duration=.3, wall_timeout=10.)
    settings.update(getattr(request, 'param', {}))
    for key, value in settings.items():
        monkeypatch.setitem(DEFAULTS, key, value)
    node = TurtleBotController()
    node.timer.cancel()
    node.watchdog.cancel()
    now = [node.get_clock().now().nanoseconds * 1e-9]
    from rclpy.time import Time
    monkeypatch.setattr(node, 'get_clock', lambda: SimpleNamespace(
        now=lambda: Time(nanoseconds=int(now[0]*1e9))))

    def feed(pose, measured=(0., 0.), step=1/30):
        now[0] += step
        msg = Odometry()
        stamp_ns = int(now[0]*1e9)
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 10**9)
        msg.header.frame_id, msg.child_frame_id = 'odom', 'base_footprint'
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(pose[0]), float(pose[1])
        msg.pose.pose.orientation.z = math.sin(pose[2]/2)
        msg.pose.pose.orientation.w = math.cos(pose[2]/2)
        msg.twist.twist.linear.x, msg.twist.twist.angular.z = measured
        node._odometry(msg)
        node._control()
    try:
        yield node, feed, now
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize('initial', [(0., 0., 0.), (-.4, .6, -2.)])
def test_reaches_fixed_start_before_reference_clock_and_integrators_run(acquisition_node, initial):
    node, feed, now = acquisition_node
    pose = list(initial)
    reference = node.trajectory.sample(0.)
    assert (reference.x, reference.y, reference.theta) == pytest.approx((1., 1., 0.))
    measured = (0., 0.)
    for _ in range(5400):
        feed(pose, measured)
        if node.start_time is not None:
            break
        assert node.rows == 0 and node.controller.z1 == node.controller.z2 == 0
        assert not node.done
        measured = node.previous
        pose[0] += measured[0]*math.cos(pose[2])/30
        pose[1] += measured[0]*math.sin(pose[2])/30
        pose[2] += measured[1]/30
    else:
        pytest.fail('Never reached the fixed trajectory start')
    assert math.hypot(pose[0]-1., pose[1]-1.) <= .03
    assert abs(math.atan2(math.sin(pose[2]), math.cos(pose[2]))) <= .05
    assert node.phase == 'tracking' and node.rows == 0
    assert node.trajectory.sample(0.) == reference  # Never translated to the placed pose.
    initial_point = node.actual_path.poses[0].pose.position
    assert (initial_point.x, initial_point.y) == pytest.approx(initial[:2])
    approach_path_count = len(node.actual_path.poses)
    for _ in range(12):
        feed(pose)
    assert node.done and not node.fault_reason and node.rows > 0
    assert len(node.actual_path.poses) > approach_path_count  # Approach trail survives handover.
    assert len(node.desired_path.poses) == 801
    node.close()
    status = json.loads(node.log_path.with_suffix('.status.json').read_text())
    assert status['tracking_started'] and status['approach_samples'] > 0
    assert node.approach_path.read_text().count('\n') > 2


def test_acquisition_timeout_stops_without_starting_reference(acquisition_node):
    node, feed, now = acquisition_node
    feed((0., 0., 0.))
    node.operation_start_time = now[0] - node.p['approach_timeout']
    feed((0., 0., 0.))
    assert node.done and 'Timed out acquiring' in node.fault_reason
    assert node.start_time is None and node.rows == 0


@pytest.mark.parametrize('acquisition_node', [dict(approach_min_angular_velocity=.25,
    start_position_tolerance=.005, start_yaw_tolerance=.05)], indirect=True)
def test_heading_dead_zone_does_not_prevent_start_to_tracking_transition(acquisition_node):
    node, feed, now = acquisition_node
    pose, measured_w, dt = [.996, 1.0004, .093], 0., 1/30
    for _ in range(600):
        feed(pose, (0., measured_w))
        if node.start_time is not None:
            break
        assert node.rows == 0 and not node.done
        w = int(node.previous[1] * 100) / 100.
        w = w if abs(w) >= .18 else 0.
        measured_w += (w - measured_w) * dt / .30
        pose[2] += measured_w * dt
    assert node.phase == 'tracking' and node.start_time is not None
    assert abs(pose[2]) <= node.p['start_yaw_tolerance']
    for _ in range(12):
        feed(pose)
    assert node.rows > 0 and node.done and not node.fault_reason


def test_stale_odometry_during_acquisition_stops(acquisition_node):
    node, feed, now = acquisition_node
    feed((0., 0., 0.))
    now[0] += .5
    node._control()
    assert node.done and 'odometry' in node.fault_reason.lower()
    assert node.start_time is None


def test_full_reference_and_late_rviz_subscriber_before_odometry(acquisition_node):
    import time
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from nav_msgs.msg import Path
    node, feed, now = acquisition_node
    assert node.pose is None and node.start_time is None and node.rows == 0
    points = node.desired_path.poses
    assert len(points) == 801
    assert (points[0].pose.position.x, points[0].pose.position.y) == pytest.approx((1, 1))
    assert (points[-1].pose.position.x, points[-1].pose.position.y) == pytest.approx((1, 1))
    assert min(p.pose.position.x for p in points) == pytest.approx(.5)
    assert max(p.pose.position.x for p in points) == pytest.approx(1.5)
    assert min(p.pose.position.y for p in points) == pytest.approx(1.)
    assert max(p.pose.position.y for p in points) == pytest.approx(2.)
    peer = Node('late_rviz_path_test')
    received = []
    subscription = peer.create_subscription(Path, node.path_publishers[0].topic_name,
        received.append, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    try:
        deadline = time.monotonic() + 2.
        while not received and time.monotonic() < deadline:
            rclpy.spin_once(peer, timeout_sec=.02)
        assert received and len(received[-1].poses) == 801
        assert received[-1].header.frame_id == 'odom'
        assert not node.actual_path.poses  # No invented robot movement.
    finally:
        peer.destroy_node()
