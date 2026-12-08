"""Direct hardware mode on isolated mock topics; never connects to a robot."""
import os
import time

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('STA_ROS_TESTS') != '1',
                                reason='Opt-in DDS tests require an isolated ROS domain')


@pytest.fixture(params=['twist', 'twist_stamped'])
def direct_controller(monkeypatch, request):
    import rclpy
    from rclpy.node import Node
    from sta_controller.turtlebot3_controller import DEFAULTS, TurtleBotController
    rclpy.init()
    for key, value in dict(check_robot_connection=False, command_type=request.param,
                           enable_logging=False, publish_paths=False,
                           odom_topic='/sta_direct_test/odom', cmd_vel_topic='/sta_direct_test/cmd',
                           startup_timeout=0.1, max_control_dt=0.25).items():
        monkeypatch.setitem(DEFAULTS, key, value)
    peer = Node('sta_direct_test_peer')
    node = TurtleBotController()

    def spin(duration, publish=None):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            if publish:
                from nav_msgs.msg import Odometry
                msg = Odometry()
                msg.header.stamp = peer.get_clock().now().to_msg()
                msg.header.frame_id = 'odom'
                msg.child_frame_id = 'base_footprint'
                msg.pose.pose.orientation.w = 1.0
                publish.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.002)
            rclpy.spin_once(peer, timeout_sec=0.002)
    try:
        yield node, peer, spin
    finally:
        node.done = True
        node.close()
        node.destroy_node()
        peer.destroy_node()
        rclpy.shutdown()


def test_start_without_connection_and_late_odometry(direct_controller):
    from nav_msgs.msg import Odometry
    node, peer, spin = direct_controller
    assert node.publisher is not None
    assert node.publisher.get_subscription_count() == 0
    spin(0.35)  # Longer than startup_timeout: absence of hardware does not fail.
    assert not node.done and node.start_time is None and node.rows == 0
    publisher = peer.create_publisher(Odometry, '/sta_direct_test/odom', 10)
    spin(0.5, publisher)
    # Calculation and publishing do not depend on a discovered command receiver.
    assert node.rows > 3 and not node.done
    spin(0.4)  # Loss of required feedback still stops the controller.
    assert node.done and 'odometry' in node.fault_reason.lower()


def test_receiver_disappearing_does_not_stop_direct_mode(direct_controller):
    from nav_msgs.msg import Odometry
    node, peer, spin = direct_controller
    commands = []
    receiver = peer.create_subscription(node.message_class, '/sta_direct_test/cmd', commands.append, 10)
    publisher = peer.create_publisher(Odometry, '/sta_direct_test/odom', 10)
    spin(0.5, publisher)
    assert commands and node.rows > 3
    peer.destroy_subscription(receiver)
    spin(0.3, publisher)
    assert not node.done


def test_missing_bringup_is_reported_without_fault_or_motion(direct_controller, monkeypatch):
    from nav_msgs.msg import Odometry
    node, peer, spin = direct_controller
    warnings = []
    monkeypatch.setattr(node.get_logger(), 'warning', warnings.append)
    node.last_startup_diagnostic_wall -= 6.
    node._watchdog()
    assert len(warnings) == 1 and 'no publisher is visible' in warnings[0]
    assert 'turtlebot3_bringup robot.launch.py' in warnings[0]
    assert not node.done and node.start_time is None and node.rows == 0
    node._watchdog()
    assert len(warnings) == 1  # Diagnostics are throttled, not printed each timer tick.
    publisher = peer.create_publisher(Odometry, '/sta_direct_test/odom', 10)
    spin(.5, publisher)
    assert node.rows > 3 and not node.done
