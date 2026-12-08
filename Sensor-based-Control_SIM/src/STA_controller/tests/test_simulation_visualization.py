"""Live truth visualization must retain physical displacement and vector norms."""
import math
import json
from types import SimpleNamespace

import pytest

from sta_controller.makita_blower import DIRECTIONS, override_load_case, target_force_settings
from sta_controller.simulation_model import blower_wrench
from sta_controller.simulation_visualization import TruthDisplayFrame
from test_makita_blower import settings


def test_wrench_clear_acknowledges_the_real_empty_service_response():
    pytest.importorskip('rclpy')
    from gazebo_msgs.srv import LinkRequest
    from sta_controller.simulation_interfaces import clear_wrench_acknowledged
    response = LinkRequest.Response()
    future = SimpleNamespace(done=lambda: True, exception=lambda: None, result=lambda: response)
    assert clear_wrench_acknowledged(future)
    future.exception = lambda: RuntimeError('service failed')
    assert not clear_wrench_acknowledged(future)


def test_guard_retains_first_threshold_crossing_while_truth_logging_continues(tmp_path):
    pytest.importorskip('rclpy')
    from nav_msgs.msg import Odometry
    from sta_controller.simulation_interfaces import TruthAndBlower
    node = object.__new__(TruthAndBlower)
    node.closed, node.metadata, node.output_dir = False, {}, tmp_path
    node.truth_path_publisher = None
    rows = []
    node.truth_writer = SimpleNamespace(writerow=rows.append)
    for stamp, pitch in [(1, .8), (2, 1.1)]:
        msg = Odometry()
        msg.header.frame_id, msg.header.stamp.sec = 'world', stamp
        msg.pose.pose.orientation.y = math.sin(pitch/2)
        msg.pose.pose.orientation.w = math.cos(pitch/2)
        node.ground_truth(msg)
    guard = json.loads((tmp_path/'safety_abort.json').read_text())
    assert guard['sim_time'] == 1.
    assert guard['pitch'] == pytest.approx(.8)
    assert len(rows) == 2


def test_truth_frame_interpolates_yaw_wrap_and_never_follows_later_slip():
    frame = TruthDisplayFrame()
    frame.append(1., 2., 4., math.radians(179.))
    frame.append(2., 4., 4., math.radians(-179.))
    assert not frame.align_origin(.5)
    assert frame.align_origin(1.5)
    assert frame.origin == pytest.approx((3., 4., math.pi))
    position, q = frame.pose((3.1, 4., .1), (0., 0., 1., 0.))
    assert position == pytest.approx((-.1, 0., .1))
    assert q == pytest.approx((0., 0., 0., 1.))
    frame.append(3., 8., 4., 0.)
    assert frame.align_origin(3.)
    assert frame.origin == pytest.approx((3., 4., math.pi))


@pytest.mark.parametrize('direction', DIRECTIONS)
@pytest.mark.parametrize('frame', ['world', 'body'])
def test_full_capacity_is_total_force_in_all_directions(direction, frame):
    s = target_force_settings(override_load_case(settings(), 1., direction, frame, 'upper'))
    b = s['disturbance']
    b.update(enabled=True, position=[0.,0.,0.], activation_mode='time_window',
             reference_distance=1., distance_exponent=0.)
    quaternion = (0., 0., math.sqrt(.5), math.sqrt(.5))
    wrench = blower_wrench(b, (0.,0.,0.), quaternion, 10.)
    assert math.sqrt(sum(v*v for v in wrench[:3])) == pytest.approx(10.9)
    if direction == '+x':
        assert wrench[:3] == pytest.approx((10.9,0.,0.) if frame == 'world' else (0.,10.9,0.))
    assert s['disturbance']['offset_from_com'] == [.05,0.,.12]


def test_force_fraction_override_cannot_silently_replace_a_measurement():
    s = settings()
    s['blower_model']['measured_target_force_n'] = .8
    with pytest.raises(ValueError, match='measured_target_force_n'):
        override_load_case(s, fraction=1.)


def test_actual_path_and_force_arrow_use_true_position_instead_of_odometry(tmp_path):
    pytest.importorskip('rclpy')
    from nav_msgs.msg import Odometry, Path
    from sta_controller.simulation_interfaces import TruthAndBlower
    from visualization_msgs.msg import Marker
    node = object.__new__(TruthAndBlower)
    node.output_dir = tmp_path
    node.display_frame = TruthDisplayFrame()
    node.display_path = Path()
    node.display_reference_frame = 'odom'
    node.display_path.header.frame_id = 'odom'
    node.last_display_stamp = node.last_path_stamp = float('-inf')
    paths, poses, markers = [], [], []
    node.truth_path_publisher = SimpleNamespace(publish=paths.append)
    node.truth_pose_publisher = SimpleNamespace(publish=poses.append)
    node.marker_publisher = SimpleNamespace(publish=markers.append)
    (tmp_path/'encoder_origin.json').write_text('{"sim_time": 1.0}')
    msg = Odometry()
    msg.header.frame_id = 'world'; msg.header.stamp.sec = 1
    msg.pose.pose.orientation.w = 1.
    msg.pose.pose.position.x = 2.
    node.publish_truth_display(msg)
    # Robot slides 10 cm sideways; there is no odometry subscription here.
    msg.header.stamp.sec = 2
    msg.pose.pose.position.y = .1
    node.publish_truth_display(msg)
    assert poses[-1].pose.pose.position.y == pytest.approx(.1)
    assert paths[-1].header.frame_id == 'odom'
    assert paths[-1].poses[-1].pose.position.y == pytest.approx(.1)
    s = target_force_settings(override_load_case(settings(), 1.))
    node.blower = s['disturbance']
    node.blower.update(enabled=True, position=[0.,0.,0.], activation_mode='time_window',
                       reference_distance=1.,distance_exponent=0.)
    node.truth, node.epoch = msg, 0.
    node.publish_force_arrow(10.)
    arrow = markers[-1]
    assert arrow.type == Marker.ARROW
    assert arrow.points[0].y == pytest.approx(.1)
    assert arrow.points[1].y-arrow.points[0].y == pytest.approx(.035*10.9)
    node.publish_force_arrow(53.)
    assert markers[-1].action == Marker.DELETE
    node.metadata, node.accepted = {}, 1
    node.publish_disturbance_marker(10., trial_ended=True)
    assert 'TRIAL ENDED' in markers[-2].text
    assert 'Force = 0 N' in markers[-2].text
    assert markers[-1].action == Marker.DELETE
