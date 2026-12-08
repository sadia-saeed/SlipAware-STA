"""Persistent, hysteretic wheel/RF2O velocity disagreement; no truth inputs."""
import math


class SlipDetector:
    def __init__(self, cfg):
        self.cfg=cfg;self.slip=False;self.enter_since=self.clear_since=None
        self.last_time=None;self.confidence=0.;self.residual=0.

    def update(self, stamp, wheel_v, lidar_v, yaw_rate, reliable=True, lateral_v=0.):
        if self.last_time is not None and (stamp<=self.last_time or stamp-self.last_time>.5):
            self.enter_since=self.clear_since=None
        self.last_time=stamp
        finite=all(math.isfinite(x) for x in (stamp,wheel_v,lidar_v,yaw_rate,lateral_v))
        usable=(reliable and finite and abs(yaw_rate)<=self.cfg['max_turn_rate'])
        moving=finite and max(abs(wheel_v),math.hypot(lidar_v,lateral_v))>=self.cfg['min_speed']
        self.residual=math.hypot(wheel_v-lidar_v,lateral_v) if finite else float('inf')
        self.confidence=min(1.,self.residual/self.cfg['enter_error']) if usable and moving else 0.
        if not usable:
            self.enter_since=self.clear_since=None
        elif not self.slip:
            if moving and self.residual>=self.cfg['enter_error']:
                if self.enter_since is None:self.enter_since=stamp
                if stamp-self.enter_since>=self.cfg['enter_seconds']:
                    self.slip=True;self.clear_since=None
            else:self.enter_since=None
        else:
            if self.residual<=self.cfg['exit_error']:
                if self.clear_since is None:self.clear_since=stamp
                if stamp-self.clear_since>=self.cfg['clear_seconds']:
                    self.slip=False;self.enter_since=None
            else:self.clear_since=None
        return self.slip

    def wheel_variance(self):
        return self.cfg['wheel_slip_stddev']**2 if self.slip else self.cfg['wheel_stddev']**2
