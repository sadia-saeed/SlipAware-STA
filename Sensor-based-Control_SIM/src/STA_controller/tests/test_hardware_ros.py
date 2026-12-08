"""Opt-in isolated DDS fixtures. Topics never use a real robot's /cmd_vel."""
import os
import time

import pytest

pytestmark=pytest.mark.skipif(os.environ.get('STA_HARDWARE_ROS_TESTS')!='1',reason='Opt-in isolated mock DDS tests')


@pytest.fixture
def hardware_peer(monkeypatch,tmp_path,request):
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist,TwistStamped
    from nav_msgs.msg import Odometry
    from sta_controller.hardware import HardwareController
    from sta_controller.turtlebot3_controller import DEFAULTS
    rclpy.init()
    for key,value in dict(enable_logging=True,output_directory=str(tmp_path),
        odom_topic='/sta_hardware_test/odom',cmd_vel_topic='/sta_hardware_test/cmd',
        experiment_duration=.4,wall_timeout=.4,max_linear_velocity=.12,max_angular_velocity=.8,
        max_linear_acceleration=.1,max_angular_acceleration=.6,max_wheel_speed=.14).items():
        monkeypatch.setitem(DEFAULTS,key,value)
    peer=Node('sta_hardware_test_peer')
    cls=TwistStamped if getattr(request,'param','twist')=='stamped' else Twist
    commands=[]
    subscription=peer.create_subscription(cls,'/sta_hardware_test/cmd',commands.append,10)
    publisher=peer.create_publisher(Odometry,'/sta_hardware_test/odom',10)
    node=HardwareController()
    def spin(duration=.2,publish=True):
        deadline=time.monotonic()+duration
        while time.monotonic()<deadline:
            if publish:
                msg=Odometry();msg.header.stamp=peer.get_clock().now().to_msg()
                msg.header.frame_id='odom';msg.child_frame_id='base_footprint';msg.pose.pose.orientation.w=1.
                publisher.publish(msg)
            if node.publisher is None and not node.done:node._discover_command_interface()
            rclpy.spin_once(node,timeout_sec=.002);rclpy.spin_once(peer,timeout_sec=.002)
    def twist(message):return message.twist if cls is TwistStamped else message
    try:
        spin(.55)
        yield node,peer,commands,spin,twist
    finally:
        node.done=True;node.close();node.destroy_node();peer.destroy_node();rclpy.shutdown()


@pytest.mark.parametrize('hardware_peer',['twist','stamped'],indirect=True)
def test_disarmed_readiness_qos_types_and_motion_gate(hardware_peer):
    node,peer,commands,spin,twist=hardware_peer
    result=node.live_checks(stationary=True)
    assert result['odom_samples']>=5 and not result['motion_enabled']
    assert node.get_parameter('use_sim_time').value is False
    assert node.timer.is_canceled() and node.watchdog.is_canceled()
    with pytest.raises(RuntimeError):node._publish(.03,0)
    spin(.1)
    assert commands and all(twist(m).linear.x==twist(m).angular.z==0 for m in commands)


def test_native_tracking_log_completion_and_shutdown(hardware_peer):
    node,peer,commands,spin,twist=hardware_peer
    # This is test-only arming of a node connected exclusively to the mock topics above.
    node.motion_enabled=True;node.timer.reset();node.watchdog.reset();spin(.7)
    assert node.done and not node.fault_reason and node.rows>5
    assert any(twist(m).linear.x!=0 for m in commands)
    assert twist(commands[-1]).linear.x==twist(commands[-1]).angular.z==0
    assert node.log_path.exists()


def test_stale_native_odometry_fault_stops_without_fallback(hardware_peer):
    node,peer,commands,spin,twist=hardware_peer
    node.motion_enabled=True;node.timer.reset();node.watchdog.reset();spin(.08);spin(.32,publish=False)
    assert node.done and 'odometry' in node.fault_reason.lower()
    assert twist(commands[-1]).linear.x==twist(commands[-1]).angular.z==0


def test_conflicting_publisher_blocks_motion(hardware_peer):
    from geometry_msgs.msg import Twist
    node,peer,commands,spin,twist=hardware_peer
    conflict=peer.create_publisher(Twist,'/sta_hardware_test/cmd',1)
    spin(.15)
    with pytest.raises(RuntimeError,match='publisher'):node.live_checks()
    assert not node.motion_enabled


def test_shutdown_sends_zero_to_mock_receiver(hardware_peer):
    node,peer,commands,spin,twist=hardware_peer
    node.motion_enabled=True;node._publish(.03,0);spin(.05)
    node.close();spin(.1)
    assert twist(commands[-1]).linear.x==twist(commands[-1]).angular.z==0


def test_incompatible_actual_receiver_qos_is_rejected(hardware_peer):
    from geometry_msgs.msg import Twist
    from rclpy.qos import QoSProfile,DurabilityPolicy
    node,peer,commands,spin,twist=hardware_peer
    incompatible=peer.create_subscription(Twist,'/sta_hardware_test/cmd',lambda msg:None,
        QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    spin(.2)
    with pytest.raises(RuntimeError,match='QoS'):node.live_checks()
    assert not node.motion_enabled
