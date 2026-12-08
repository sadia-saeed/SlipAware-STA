"""Presentation contracts: honest telemetry and a read-only ROS interface."""
import ast
from pathlib import Path

import numpy as np
import pytest

from sta_controller.method_dashboard import DashboardModel, to_markers


def labels(items):
    return [item.text for item in items if item.kind == 'text']


def healthy_model():
    model = DashboardModel()
    model.odometry('fused', 10., 100., .4, .7, .2, .08, [[.01, 0.], [0., .04]])
    model.slip_status({'stamp': 10., 'healthy': True, 'fault': False, 'slip': False,
                       'wheel_v': .08, 'lidar_v': .07, 'residual': .01}, 100.)
    return model


def test_missing_or_stale_inputs_never_appear_healthy():
    model = DashboardModel()
    assert model.health(100.)[0] == 'WAITING FOR LOCALIZATION'
    assert not model.motion and not model.variance
    model = healthy_model()
    assert model.health(100.)[0] == 'LOCALIZATION HEALTHY'
    assert model.health(102.)[0] == 'WAITING FOR LOCALIZATION'
    assert 'GRIP NORMAL' not in labels(model.draw(12., 102.))


def test_slip_is_observed_and_does_not_invent_covariance_or_pose():
    model = healthy_model()
    before = dict(model.streams['fused'].values)
    model.slip_status({'stamp': 10.1, 'healthy': True, 'fault': False, 'slip': True,
                       'wheel_v': .15, 'lidar_v': .01, 'residual': .14}, 100.)
    items = model.draw(10.1, 100.)
    assert 'SLIP DETECTED' in labels(items)
    assert not model.variance  # A slip flag is not an EKF covariance measurement.
    assert model.streams['fused'].values == before
    model.wheel_variance(10.1, 100., .25)
    assert 'R(vx) = 2.50e-01' in labels(model.draw(10.1, 100.))


def test_uncertainty_ellipse_uses_real_pose_covariance():
    items = healthy_model().draw(10., 100.)
    ellipse = next(item for item in items if item.group == 'uncertainty')
    points = np.asarray(ellipse.points)
    assert np.ptp(points[:, 1])/np.ptp(points[:, 0]) == pytest.approx(2.)
    assert 'sigma x/y  10.0 / 20.0 cm' in labels(items)


def test_telemetry_gaps_are_not_drawn_as_continuous_measurements():
    model = healthy_model()
    for t in (8., 8.2, 9.5, 9.7):
        model.wheel_variance(t, 100., 1e-4)
    segments = [item for item in model.draw(10., 100.) if item.group == 'encoder_variance']
    assert len(segments) == 2


def test_invalid_measurements_do_not_create_invalid_rviz_geometry():
    model = healthy_model()
    model.odometry('fused', 10.1, 100., float('nan'), .2, .1, .1)
    model.wheel_variance(10.1, 100., float('nan'))
    model.wheel_variance(10.2, 100., -1.)
    assert not model.variance
    assert model.health(100.)[0] == 'WAITING FOR FUSED POSE'
    items = model.draw(10.2, 100.)
    for item in items:
        assert np.isfinite(item.position).all()
        assert np.isfinite(item.size).all()
        assert np.isfinite(item.rgba).all()
        assert np.isfinite(item.points).all()


def test_marker_output_expires_instead_of_leaving_frozen_live_telemetry():
    from builtin_interfaces.msg import Time
    from visualization_msgs.msg import Marker
    result = to_markers(healthy_model().draw(10., 100.), 'odom', Time(sec=10))
    assert result.markers[0].action == Marker.DELETEALL
    assert all(marker.lifetime.sec == 2 for marker in result.markers[1:])
    assert len({(marker.ns, marker.id) for marker in result.markers}) == len(result.markers)
    assert all(marker.header.frame_id == 'odom' for marker in result.markers)


def test_ros_interface_can_only_publish_visualization():
    source = Path(__file__).parents[1]/'sta_controller/method_dashboard.py'
    tree = ast.parse(source.read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    assert not {call.func.attr for call in calls} & {
        'create_client', 'create_service', 'set_parameters', 'set_parameters_atomically',
        'sendTransform', 'call_async'}
    publishers = [call for call in calls if call.func.attr == 'create_publisher']
    assert len(publishers) == 1
    assert ast.literal_eval(publishers[0].args[1]) == '/sta_visualization/dashboard'
    imports = [ast.get_source_segment(source.read_text(), node) for node in ast.walk(tree)
               if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert not any(name in text for text in imports for name in ('super_twisting', 'sensor_adapter', 'slip_detector', 'hardware'))


def test_rviz_word_layout_avoids_fixed_space_width_and_unsupported_unicode():
    from sta_controller.method_dashboard import Canvas, text_runs
    canvas = Canvas()
    canvas.text(5., 2., 'Wheel variance [m²/s²]', .2)
    runs = list(text_runs(canvas.items))
    assert all(' ' not in item.text and item.text.isascii() for item in runs)
    assert '[m^2/s^2]' in [item.text for item in runs]
    assert max(item.position[0] for item in runs)-min(item.position[0] for item in runs) < 2.5
