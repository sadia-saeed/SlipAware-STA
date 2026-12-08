"""Opt-in ROS transport/safety tests, run in a separate domain from Gazebo.

STA_ROS_TESTS=1 ROS_DOMAIN_ID=84 python3 -m pytest tests/test_ros_adapter.py
Synthetic odometry here is exclusively a test fixture, never experiment data.
"""
import math
import os
import time

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('STA_ROS_TESTS') != '1',
                                reason='Opt-in DDS tests require an isolated ROS domain')


@pytest.fixture
def adapter(monkeypatch, request):
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist, TwistStamped
    from nav_msgs.msg import Odometry
    from sta_controller.turtlebot3_controller import DEFAULTS, TurtleBotController
    rclpy.init()
    monkeypatch.setitem(DEFAULTS, 'enable_logging', False)
    monkeypatch.setitem(DEFAULTS, 'experiment_duration', 10.0)
    monkeypatch.setitem(DEFAULTS, 'wall_timeout', 0.3)
    monkeypatch.setitem(DEFAULTS, 'odom_timeout', 0.15)
    monkeypatch.setitem(DEFAULTS, 'startup_timeout', 3.0)
    peer = Node('sta_test_peer')
    messages = []
    cls = TwistStamped if getattr(request, 'param', 'twist') == 'stamped' else Twist
    subscription = peer.create_subscription(cls, '/cmd_vel', messages.append, 10)
    publisher = peer.create_publisher(Odometry, '/odom', 10)
    node = TurtleBotController()

    def spin(seconds=0.1, publish=True):
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            if publish:
                msg = Odometry()
                msg.header.stamp = peer.get_clock().now().to_msg()
                msg.header.frame_id = 'odom'
                msg.child_frame_id = 'base_footprint'
                msg.pose.pose.orientation.w = 1.0
                publisher.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.002)
            rclpy.spin_once(peer, timeout_sec=0.002)

    def twist(msg):
        return msg.twist if isinstance(msg, TwistStamped) else msg

    try:
        yield node, peer, messages, spin, twist
    finally:
        node.done = True
        node.close()
        node.destroy_node()
        peer.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize('adapter', ['twist', 'stamped'], indirect=True)
def test_transport_readiness_actual_motion_command_and_shutdown(adapter):
    node, peer, messages, spin, twist = adapter
    spin(0.5, publish=False)
    assert node.start_time is None
    assert all(twist(m).linear.x == 0 and twist(m).angular.z == 0 for m in messages)
    spin(0.4)
    assert node.rows > 5 and not node.done
    assert any(twist(m).linear.x > 0 for m in messages)
    if messages and hasattr(messages[-1], 'header'):
        assert messages[-1].header.frame_id == 'base_footprint'
        assert messages[-1].header.stamp.sec > 0
    node.timer.cancel()
    node.watchdog.cancel()
    node.close()
    spin(0.1, publish=False)
    assert twist(messages[-1]).linear.x == 0
    assert twist(messages[-1]).angular.z == 0


def test_stale_odometry_latches_zero(adapter):
    node, peer, messages, spin, twist = adapter
    spin(0.5)
    assert node.rows > 0
    spin(0.3, publish=False)
    assert node.done and 'odometry' in node.fault_reason.lower()
    assert twist(messages[-1]).linear.x == 0
    previous_rows = node.rows
    spin(0.1)
    assert node.rows == previous_rows  # Fresh odometry cannot silently resume motion.


@pytest.mark.parametrize('kind', ['nan', 'quaternion', 'frame', 'backwards'])
def test_invalid_odometry_stops(adapter, kind):
    from nav_msgs.msg import Odometry
    node, peer, messages, spin, twist = adapter
    spin(0.4)
    msg = Odometry()
    msg.header.stamp = peer.get_clock().now().to_msg()
    msg.header.frame_id = 'odom'
    msg.child_frame_id = 'base_footprint'
    msg.pose.pose.orientation.w = 1.0
    if kind == 'nan':
        msg.pose.pose.position.x = math.nan
    elif kind == 'quaternion':
        msg.pose.pose.orientation.w = 0.0
    elif kind == 'frame':
        msg.header.frame_id = 'world'
    else:
        msg.header.stamp.sec = 0
        msg.header.stamp.nanosec = 1
    node._odometry(msg)
    spin(0.1, publish=False)
    assert node.done and node.fault_reason
    assert twist(messages[-1]).linear.x == 0


def test_control_delay_stops_without_integrating_large_step(adapter):
    node, peer, messages, spin, twist = adapter
    spin(0.4)
    state = node.controller.z1, node.controller.z2
    node.last_control -= 1.0
    node._control()
    spin(0.1, publish=False)
    assert node.done and 'interval' in node.fault_reason
    assert (node.controller.z1, node.controller.z2) == state
    assert twist(messages[-1]).linear.x == 0


def test_wall_watchdog_and_clock_rewind(adapter):
    node, peer, messages, spin, twist = adapter
    spin(0.4)
    # Emulate a frozen ROS clock with a last-progress timestamp in the past.
    node.last_clock = node.get_clock().now().nanoseconds*1e-9+1.0
    node._watchdog()
    spin(0.1, publish=False)
    assert node.done and 'clock moved backwards' in node.fault_reason
    assert twist(messages[-1]).linear.x == 0


def test_wall_watchdog_for_stopped_odom(adapter):
    node, peer, messages, spin, twist = adapter
    spin(0.4)
    node.odom_wall -= 1.0
    node._watchdog()
    spin(0.1, publish=False)
    assert node.done and 'wall watchdog' in node.fault_reason
    assert twist(messages[-1]).linear.x == 0
