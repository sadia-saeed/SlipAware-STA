"""Automatic export starts after ROS shutdown and never changes motion outcome."""
import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('STA_ROS_TESTS') != '1', reason='ROS adapter import is opt-in')


@pytest.mark.parametrize('enabled,logged', [(True, True), (False, True), (True, False)])
def test_export_is_queued_only_after_logs_close_and_ros_shutdown(monkeypatch, tmp_path, enabled, logged):
    import sta_controller.turtlebot3_controller as adapter
    import sta_controller.results_export as exporter
    calls, active = [], [False]
    def init(*args, **kwargs):
        active[0] = True
    def shutdown():
        calls.append('shutdown'); active[0] = False
    node = SimpleNamespace(done=True, stop_requested=False, fault_reason='',
        p={'auto_export_results': enabled}, log_path=tmp_path/'sta.csv' if logged else None,
        close=lambda: calls.append('close_logs'), destroy_node=lambda: calls.append('destroy_node'))
    def queue(path):
        assert not active[0]
        assert calls == ['close_logs', 'destroy_node', 'shutdown']
        calls.append('export')
        return dict(state='queued', output=str(tmp_path))
    monkeypatch.setattr(adapter.rclpy, 'init', init)
    monkeypatch.setattr(adapter.rclpy, 'ok', lambda: active[0])
    monkeypatch.setattr(adapter.rclpy, 'shutdown', shutdown)
    monkeypatch.setattr(adapter, 'TurtleBotController', lambda: node)
    monkeypatch.setattr(adapter.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(exporter, 'start_results_export', queue)
    adapter.main()
    assert ('export' in calls) is (enabled and logged)


def test_missing_export_dependency_does_not_turn_completed_motion_into_failure(monkeypatch, tmp_path, capsys):
    import sta_controller.turtlebot3_controller as adapter
    import sta_controller.results_export as exporter
    node = SimpleNamespace(done=True, stop_requested=False, fault_reason='',
        p={'auto_export_results': True}, log_path=tmp_path/'sta.csv',
        close=lambda: None, destroy_node=lambda: None)
    monkeypatch.setattr(adapter.rclpy, 'init', lambda *a, **kw: None)
    monkeypatch.setattr(adapter.rclpy, 'ok', lambda: False)
    monkeypatch.setattr(adapter, 'TurtleBotController', lambda: node)
    monkeypatch.setattr(adapter.signal, 'signal', lambda *args: None)
    def fail(path):
        raise FileNotFoundError('exporter not installed')
    monkeypatch.setattr(exporter, 'start_results_export', fail)
    adapter.main()
    assert 'Results export could not start' in capsys.readouterr().out
