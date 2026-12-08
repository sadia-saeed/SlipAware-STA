"""Read-only RViz presentation of the existing sensor-fusion method.

No control-law imports, command publishers, service clients, TF broadcasters,
parameter updates, smoothing of measurements, or reimplementation of slip/EKF.
All published geometry is a schematic on /sta_visualization/dashboard.
"""
from collections import deque
from dataclasses import dataclass, field
import math
import time

import numpy as np


COLORS = {
    'background': '#101923', 'panel': '#192633', 'card': '#233444',
    'border': '#344859', 'grid': '#293c4b', 'text': '#edf4fa',
    'muted': '#a1b3c3', 'imu': '#61d8f4', 'wheel': '#ffc570',
    'lidar': '#89acff', 'fused': '#66e5b4', 'danger': '#ff7d89',
    'desired': '#edf4fa',
}


# Advance widths for RViz's bundled Liberation Sans, normalized to font height.
# Emit individual words: Humble's MovableText otherwise gives spaces a fixed
# world-space width, distorting labels when small character heights are used.
TEXT_ADVANCES = (0.2778, 0.2778, 0.355, 0.5562, 0.5562, 0.8892, 0.667, 0.1909, 0.333, 0.333, 0.3892, 0.584, 0.2778, 0.333, 0.2778, 0.2778, 0.5562, 0.5562, 0.5562, 0.5562, 0.5562, 0.5562, 0.5562, 0.5562, 0.5562, 0.5562, 0.2778, 0.2778, 0.584, 0.584, 0.584, 0.5562, 1.0151, 0.667, 0.667, 0.7222, 0.7222, 0.667, 0.6108, 0.7778, 0.7222, 0.2778, 0.5, 0.667, 0.5562, 0.833, 0.7222, 0.7778, 0.667, 0.7778, 0.7222, 0.667, 0.6108, 0.7222, 0.667, 0.9438, 0.667, 0.667, 0.6108, 0.2778, 0.2778, 0.2778, 0.4692, 0.5562, 0.333, 0.5562, 0.5562, 0.5, 0.5562, 0.5562, 0.2778, 0.5562, 0.5562, 0.2222, 0.2222, 0.5, 0.2222, 0.833, 0.5562, 0.5562, 0.5562, 0.5562, 0.333, 0.5, 0.2778, 0.5562, 0.5, 0.7222, 0.5, 0.5, 0.5, 0.334, 0.2598, 0.334, 0.584)


def color(name, alpha=1.):
    value = COLORS.get(name, name).lstrip('#')
    return tuple(int(value[i:i+2], 16)/255. for i in (0, 2, 4)) + (alpha,)


def finite(*values):
    return all(math.isfinite(float(value)) for value in values)


@dataclass
class Primitive:
    kind: str
    group: str
    position: tuple = (0., 0.)
    size: tuple = (0., 0.)
    rgba: tuple = (1., 1., 1., 1.)
    points: list = field(default_factory=list)
    text: str = ''
    width: float = .015


class Canvas:
    def __init__(self):
        self.items = []

    def rect(self, x, y, w, h, shade='panel', group='layout', alpha=1.):
        self.items.append(Primitive('rect', group, (x, y), (w, h), color(shade, alpha)))

    def text(self, x, y, text, size=.16, shade='text', group='labels'):
        self.items.append(Primitive('text', group, (x, y), (size, size), color(shade), text=text))

    def line(self, points, shade='muted', width=.015, group='layout', alpha=1.):
        if len(points) >= 2:
            self.items.append(Primitive('line', group, rgba=color(shade, alpha),
                                        points=list(points), width=width))

    def arrow(self, points, shade='muted'):
        self.line(points, shade, .018, 'pipeline')
        if len(points) >= 2:
            self.items.append(Primitive('arrow', 'pipeline', rgba=color(shade), points=list(points[-2:])))

    def dot(self, x, y, radius=.04, shade='fused', group='layout'):
        self.items.append(Primitive('dot', group, (x, y), (radius*2, radius*2), color(shade)))

    def card(self, x, y, w, h, accent):
        self.rect(x, y, w, h, 'border')
        self.rect(x, y, w-.025, h-.025, 'card')
        self.rect(x-w/2+.025, y, .035, h-.03, accent)


@dataclass
class Stream:
    stamps: deque = field(default_factory=lambda: deque(maxlen=150))
    received: float = -math.inf
    values: dict = field(default_factory=dict)

    def update(self, stamp, wall, **values):
        if finite(stamp) and (not self.stamps or stamp > self.stamps[-1]):
            self.stamps.append(float(stamp))
        self.received = wall
        self.values = values

    def fresh(self, wall):
        return wall-self.received < 1.5

    def rate(self):
        if len(self.stamps) < 3 or self.stamps[-1] <= self.stamps[0]:
            return None
        return (len(self.stamps)-1)/(self.stamps[-1]-self.stamps[0])


class DashboardModel:
    def __init__(self, window=30.):
        self.window = window
        self.streams = {name: Stream() for name in ('imu', 'wheel', 'scan', 'lidar', 'fused', 'status', 'variance')}
        self.paths = {name: deque(maxlen=1800) for name in ('wheel', 'lidar', 'fused')}
        self.desired = []
        self.motion = deque(maxlen=2000)
        self.variance = deque(maxlen=1500)
        self.status = {}
        self.pose_covariance = None
        self.controller_path_size = 0

    def odometry(self, name, stamp, wall, x, y, yaw, speed, covariance=None):
        if not finite(stamp, x, y, yaw, speed):
            self.streams[name].update(stamp, wall, valid=False)
            return
        self.streams[name].update(stamp, wall, x=x, y=y, yaw=yaw, speed=speed, valid=True)
        path = self.paths[name]
        if not path or stamp-path[-1][0] >= .15:
            path.append((stamp, x, y))
        if name == 'fused' and covariance is not None:
            matrix = np.asarray(covariance, float)
            if matrix.shape == (2, 2) and np.isfinite(matrix).all() and np.linalg.eigvalsh(matrix).min() >= 0:
                self.pose_covariance = matrix

    def slip_status(self, data, wall):
        stamp = data.get('stamp')
        if stamp is None or not finite(stamp):
            return
        self.status = dict(data)
        self.streams['status'].update(stamp, wall)
        values = [data.get(key) for key in ('wheel_v', 'lidar_v')]
        if data.get('healthy') and all(value is not None and finite(value) for value in values):
            if not self.motion or stamp > self.motion[-1][0]:
                self.motion.append((stamp, *map(float, values), bool(data.get('slip'))))

    def wheel_variance(self, stamp, wall, value):
        if not finite(stamp, value) or value <= 0:
            return
        self.streams['variance'].update(stamp, wall, value=float(value))
        if not self.variance or stamp-self.variance[-1][0] >= .1:
            self.variance.append((stamp, float(value)))

    def reference(self, points):
        if points and all(finite(x, y) for x, y in points):
            self.desired = list(points)[::max(1, len(points)//800)]

    def controller_path(self, size):
        if size and size < self.controller_path_size:
            for path in self.paths.values():
                path.clear()
        self.controller_path_size = size

    def health(self, wall):
        if not self.streams['status'].fresh(wall):
            return 'WAITING FOR LOCALIZATION', 'muted'
        if self.status.get('fault'):
            return 'LOCALIZATION FAULT', 'danger'
        if not self.status.get('healthy'):
            return 'LOCALIZATION NOT READY', 'wheel'
        fused = self.streams['fused']
        if not fused.fresh(wall) or not fused.values.get('valid'):
            return 'WAITING FOR FUSED POSE', 'wheel'
        return 'LOCALIZATION HEALTHY', 'fused'

    def stream_caption(self, name, wall, value):
        source = self.streams[name]
        if source.received == -math.inf:
            return 'Waiting for data', 'muted'
        if not source.fresh(wall):
            return 'Stale data', 'danger'
        if source.values.get('valid') is False:
            return 'Invalid estimate', 'danger'
        rate = source.rate()
        return value + (f'  |  {rate:.0f} Hz' if rate is not None else ''), name

    def draw(self, now, wall):
        c = Canvas()
        c.rect(8., 4.65, 16., 9.3, 'background')
        c.text(4.9, 8.91, 'SLIP-AWARE SENSOR FUSION', .33)
        c.text(5.15, 8.48, 'Real sensor streams  /  adaptive uncertainty  /  estimated motion', .16, 'muted')
        health, shade = self.health(wall)
        c.card(13.13, 8.87, 4.6, .48, shade)
        c.text(13.13, 8.87, health, .16, shade)
        self._pipeline(c, wall)
        self._trajectory(c, wall)
        self._motion_plot(c, now)
        self._variance_plot(c, now, wall)
        c.text(8., .16, 'OBSERVATION ONLY  |  All trajectories are estimates; no external ground truth', .13, 'muted')
        return c.items

    def _pipeline(self, c, wall):
        c.rect(8., 6.7, 15.3, 2.85)
        c.text(4.65, 8.02, 'SENSOR INPUTS', .13, 'muted')
        c.text(11.9, 8.02, 'ESTIMATION', .13, 'muted')
        imu = self.streams['imu'].values
        wheel = self.streams['wheel'].values
        scan = self.streams['scan'].values
        definitions = [
            ('imu', 7.57, 'IMU', f'Gyro z  {imu.get("gyro", 0.):+.3f} rad/s'),
            ('wheel', 6.65, 'ENCODER ODOMETRY', f'Forward  {wheel.get("speed", 0.):+.3f} m/s'),
            ('scan', 5.73, 'LIDAR SCAN', f'{scan.get("valid", 0)} / {scan.get("total", 0)} valid returns'),
        ]
        for name, y, title, caption in definitions:
            accent = 'lidar' if name == 'scan' else name
            text, state = self.stream_caption(name, wall, caption)
            state = accent if state == name else state
            c.card(1.85, y, 2.65, .73, state)
            c.text(1.85, y+.13, title, .165, accent)
            c.text(1.85, y-.15, text, .13, 'muted' if state == accent else state)
        c.card(4.8, 5.73, 2.1, .73, 'lidar')
        c.text(4.8, 5.87, 'RF2O', .18, 'lidar')
        lidar = self.streams['lidar']
        c.text(4.8, 5.58, 'Scan matching + frame alignment', .115, 'muted')
        c.arrow([(3.18, 5.73), (3.73, 5.73)], 'lidar')
        # Sensor routes terminate at separate EKF ports. Wheel/RF2O also feed
        # the existing slip detector; only the detector changes wheel variance.
        c.arrow([(3.18, 7.57), (9.5, 7.57), (9.5, 7.3), (9.92, 7.3)], 'imu')
        c.arrow([(3.18, 6.65), (6.2, 6.65), (6.2, 7.02), (9.92, 7.02)], 'wheel')
        c.arrow([(5.9, 6.65), (6.37, 6.65), (6.37, 6.42), (6.58, 6.42)], 'wheel')
        c.arrow([(5.86, 5.73), (6.35, 5.73), (6.35, 5.99), (6.58, 5.99)], 'lidar')
        c.arrow([(5.86, 5.73), (6.05, 5.73), (6.05, 5.39), (9.6, 5.39), (9.6, 6.47), (9.92, 6.47)], 'lidar')
        live_status = self.streams['status'].fresh(wall)
        slip = live_status and bool(self.status.get('slip'))
        slip_color = 'danger' if slip else 'fused' if live_status and self.status.get('healthy') else 'muted'
        c.card(7.86, 6.23, 2.55, 1.05, slip_color)
        c.text(7.86, 6.56, 'SLIP DETECTION', .17)
        c.text(7.86, 6.23, 'SLIP DETECTED' if slip else 'GRIP NORMAL' if live_status and self.status.get('healthy') else 'WAITING FOR VALID INPUTS', .145, slip_color)
        residual = self.status.get('residual')
        c.text(7.86, 5.92, f'Motion mismatch  {residual:.3f} m/s' if residual is not None and finite(residual) and live_status else 'Wheel / RF2O motion agreement', .125, 'muted')
        c.arrow([(9.15, 6.12), (9.92, 6.12)], slip_color)
        c.text(9.55, 5.9, 'wheel R', .12, 'muted')
        c.card(11.15, 6.72, 2.42, 1.64, 'fused')
        c.text(11.15, 7.19, 'ADAPTIVE EKF', .21, 'fused')
        c.text(11.15, 6.79, 'Wheel velocity + rolling constraint', .12)
        c.text(11.15, 6.48, 'RF2O position  /  IMU yaw + gyro', .12)
        c.text(11.15, 6.13, 'Slip raises encoder uncertainty', .13, 'wheel')
        c.arrow([(12.4, 6.72), (12.95, 6.72)], 'fused')
        c.card(14.16, 6.72, 2.38, 1.64, 'fused')
        c.text(14.16, 7.2, 'FUSED POSE', .2, 'fused')
        fused = self.streams['fused']
        if fused.fresh(wall) and fused.values.get('valid'):
            values = fused.values
            c.text(14.16, 6.82, f'x {values["x"]:.3f}   y {values["y"]:.3f} m', .15)
            c.text(14.16, 6.5, f'Heading  {math.degrees(values["yaw"]):+.1f} deg', .14)
            if self.pose_covariance is not None:
                sx, sy = np.sqrt(np.diag(self.pose_covariance))
                c.text(14.16, 6.16, f'sigma x/y  {sx*100:.1f} / {sy*100:.1f} cm', .13, 'muted')
        else:
            c.text(14.16, 6.65, 'Waiting for a valid estimate', .14, 'muted')

    def _trajectory(self, c, wall):
        c.rect(3.35, 2.74, 5.95, 4.55)
        c.text(3.35, 4.68, 'TRAJECTORY  /  odom coordinates', .19)
        for x, shade, label in [(1.12, 'desired', 'Reference'), (2.59, 'fused', 'Fused'),
                                (3.9, 'wheel', 'Encoder'), (5.21, 'lidar', 'RF2O')]:
            c.line([(x-.44, 4.3), (x-.24, 4.3)], shade, .025)
            c.text(x+.14, 4.3, label, .13, shade)
        fused = self.streams['fused']
        if self.desired:
            data = self.desired
        elif fused.values.get('valid'):
            x, y = fused.values['x'], fused.values['y']
            data = [(x-.5, y-.5), (x+.5, y+.5)]
        else:
            data = [(0., 0.), (1., 1.)]
        a = np.asarray(data)
        low, high = a.min(axis=0), a.max(axis=0)
        center = (low+high)/2
        span = max(1.2, float((high-low).max())*1.35)
        left, bottom, side = 2.075, 1.27, 2.55
        def mapped(x, y):
            return left+(x-center[0]+span/2)*side/span, bottom+(y-center[1]+span/2)*side/span
        def inside(x, y):
            return abs(x-center[0]) <= span/2 and abs(y-center[1]) <= span/2
        for fraction in (0., .25, .5, .75, 1.):
            xx, yy = left+side*fraction, bottom+side*fraction
            c.line([(xx, bottom), (xx, bottom+side)], 'grid', .009, 'trajectory_grid')
            c.line([(left, yy), (left+side, yy)], 'grid', .009, 'trajectory_grid')
            if fraction in (0., .5, 1.):
                c.text(xx, bottom-.18, f'{center[0]+(fraction-.5)*span:.1f}', .12, 'muted')
                c.text(left-.29, yy, f'{center[1]+(fraction-.5)*span:.1f}', .12, 'muted')
        c.text(left+side/2, bottom-.43, 'x [m]', .13, 'muted')
        c.text(left-.67, bottom+side/2, 'y [m]', .13, 'muted')
        if self.desired:
            for i in range(0, len(self.desired)-1, 5):
                c.line([mapped(*point) for point in self.desired[i:i+3]], 'desired', .018, 'reference_path', .8)
        for name, shade, width, alpha in [('wheel', 'wheel', .016, .5), ('lidar', 'lidar', .02, .75), ('fused', 'fused', .03, 1.)]:
            if not self.streams[name].fresh(wall):alpha *= .3
            segment = []
            for _, x, y in self.paths[name]:
                if inside(x, y):
                    segment.append(mapped(x, y))
                else:
                    c.line(segment, shade, width, name+'_path', alpha);segment = []
            c.line(segment, shade, width, name+'_path', alpha)
        if fused.fresh(wall) and fused.values.get('valid'):
            p = fused.values;x, y = p['x'], p['y']
            if inside(x, y):
                if self.pose_covariance is not None:
                    eigenvalues, vectors = np.linalg.eigh(self.pose_covariance)
                    points = []
                    for angle in np.linspace(0, 2*math.pi, 65):
                        offset = vectors @ (2*np.sqrt(eigenvalues)*[math.cos(angle), math.sin(angle)])
                        if inside(x+offset[0], y+offset[1]):
                            points.append(mapped(x+offset[0], y+offset[1]))
                    c.line(points, 'fused', .012, 'uncertainty', .6)
                px, py = mapped(x, y)
                c.dot(px, py, .045, 'fused', 'robot_pose')
                c.arrow([(px, py), (px+.2*math.cos(p['yaw']), py+.2*math.sin(p['yaw']))], 'fused')
        if not self.desired:
            c.text(3.35, 4.01, 'Reference appears when the controller starts', .125, 'muted')
        c.text(3.35, .62, 'Ellipse: 2-sigma EKF position uncertainty', .125, 'muted')

    def _axes(self, c, center_y, title, subtitle, low, high, log=False):
        c.rect(11.02, center_y, 8.95, 2.12)
        c.text(10.98, center_y+.79, title, .19)
        c.text(10.98, center_y+.48, subtitle, .13, 'muted')
        left, right, bottom, top = 7.23, 15.05, center_y-.65, center_y+.18
        for fraction in (0., .5, 1.):
            y = bottom+(top-bottom)*fraction
            c.line([(left, y), (right, y)], 'grid', .009, 'chart_grid')
            value = low+(high-low)*fraction
            label = f'1e{value:+.0f}' if log else f'{value:+.2f}'
            c.text(left-.37, y, label, .12, 'muted')
            x = left+(right-left)*fraction
            c.line([(x, bottom), (x, top)], 'grid', .009, 'chart_grid')
            c.text(x, bottom-.2, f'{-round((1-fraction)*self.window)} s', .12, 'muted')
        return left, right, bottom, top

    def _motion_plot(self, c, now):
        rows = [row for row in self.motion if now-self.window <= row[0] <= now]
        values = [value for row in rows for value in row[1:3]]
        low, high = min([-.02]+values), max([.08]+values)
        padding = max(.01, (high-low)*.12);low -= padding;high += padding
        left, right, bottom, top = self._axes(c, 3.95, 'MOTION AGREEMENT  [m/s]',
            'Amber: encoder forward speed    Blue: RF2O forward speed    Red band: detected slip', low, high)
        def point(stamp, value):
            return left+(stamp-(now-self.window))/self.window*(right-left), bottom+(value-low)/(high-low)*(top-bottom)
        for a, b in zip(rows, rows[1:]):
            if a[3] and 0 < b[0]-a[0] < .6:
                x1, _ = point(a[0], 0);x2, _ = point(b[0], 0)
                c.rect((x1+x2)/2, (bottom+top)/2, x2-x1, top-bottom, 'danger', 'slip_intervals', .14)
        for column, shade in [(1, 'wheel'), (2, 'lidar')]:
            segment = []
            for i, row in enumerate(rows):
                if i and row[0]-rows[i-1][0] > .6:
                    c.line(segment, shade, .024, 'motion_agreement');segment = []
                segment.append(point(row[0], row[column]))
            c.line(segment, shade, .024, 'motion_agreement')
        if not rows:
            c.text(11.05, (bottom+top)/2, 'Waiting for validated wheel / RF2O measurements', .15, 'muted')

    def _variance_plot(self, c, now, wall):
        left, right, bottom, top = self._axes(c, 1.61, 'ADAPTIVE ENCODER UNCERTAINTY  [m²/s²]',
            'Actual wheel input covariance R(vx)  /  larger variance reduces encoder influence', -6., 0., log=True)
        rows = [row for row in self.variance if now-self.window <= row[0] <= now]
        points = []
        for stamp, value in rows:
            x = left+(stamp-(now-self.window))/self.window*(right-left)
            y = bottom+(max(-6., min(0., math.log10(value)))+6)/6*(top-bottom)
            points.append((x, y))
        # Never connect a stale interval as if it were a continuing measurement.
        segment = []
        for i, point in enumerate(points):
            if i and rows[i][0]-rows[i-1][0] > .6:
                c.line(segment, 'fused', .025, 'encoder_variance');segment = []
            segment.append(point)
        c.line(segment, 'fused', .025, 'encoder_variance')
        source = self.streams['variance']
        if source.fresh(wall):
            c.text(14.12, 1.88, f'R(vx) = {source.values["value"]:.2e}', .13, 'fused')
        elif not rows:
            c.text(11.05, (bottom+top)/2, 'Waiting for the EKF wheel input covariance', .15, 'muted')


def text_runs(items):
    for item in items:
        if item.kind != 'text':
            yield item
            continue
        text = item.text.replace('²', '^2').replace('σ', 'sigma')
        words = text.split()
        size = item.size[0]
        widths = [sum(TEXT_ADVANCES[ord(ch)-32] if 32 <= ord(ch) < 127 else .55 for ch in word)*size for word in words]
        space = TEXT_ADVANCES[0]*size
        cursor = item.position[0]-(sum(widths)+max(0, len(words)-1)*space)/2
        for word, width in zip(words, widths):
            yield Primitive('text', item.group, (cursor+width/2, item.position[1]), item.size, item.rgba, text=word)
            cursor += width+space


def to_markers(items, frame, stamp):
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray
    array = MarkerArray()
    clear = Marker();clear.action = Marker.DELETEALL
    clear.header.frame_id = frame;clear.header.stamp = stamp
    array.markers.append(clear)
    for index, item in enumerate(text_runs(items)):
        marker = Marker();marker.header.frame_id = frame;marker.header.stamp = stamp
        marker.ns = item.group;marker.id = index;marker.action = Marker.ADD
        marker.pose.orientation.w = 1.
        marker.pose.position.x, marker.pose.position.y = item.position
        marker.pose.position.z = .08 if item.kind == 'text' else .01 if item.kind == 'rect' else .05
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = item.rgba
        marker.lifetime.sec = 2
        if item.kind == 'rect':
            marker.type = Marker.CUBE
            marker.scale.x, marker.scale.y = item.size;marker.scale.z = .002
            # Background, panels, and inset cards have ordered depths.
            marker.pose.position.z = {'background':-.04,'panel':-.03,'border':-.02,'card':-.01}.get(
                next((key for key in ('background','panel','border','card') if item.rgba == color(key)), ''), 0.)
        elif item.kind == 'text':
            marker.type = Marker.TEXT_VIEW_FACING;marker.text = item.text;marker.scale.z = item.size[0]
        elif item.kind == 'dot':
            marker.type = Marker.CYLINDER
            marker.scale.x, marker.scale.y = item.size;marker.scale.z = .004
        else:
            marker.pose.position.z = 0.
            marker.type = Marker.ARROW if item.kind == 'arrow' else Marker.LINE_STRIP
            marker.scale.x = .018 if item.kind == 'arrow' else item.width
            if item.kind == 'arrow':marker.scale.y = .07;marker.scale.z = .07
            for x, y in item.points:
                marker.points.append(Point(x=float(x), y=float(y), z=.05))
        array.markers.append(marker)
    return array


def main(args=None):
    import json
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from nav_msgs.msg import Odometry, Path
    from sensor_msgs.msg import Imu, LaserScan
    from std_msgs.msg import String
    from visualization_msgs.msg import MarkerArray

    class Dashboard(Node):
        def __init__(self):
            super().__init__('sta_method_dashboard')
            self.frame = self.declare_parameter('display_frame', 'odom').value
            self.model = DashboardModel(self.declare_parameter('window_seconds', 30.).value)
            self.output = self.create_publisher(MarkerArray, '/sta_visualization/dashboard',
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            for name, topic in [('wheel', '/odom'), ('lidar', '/localization/lidar_odom'), ('fused', '/localization/fused_odom')]:
                self.create_subscription(Odometry, topic, lambda msg, name=name: self.odometry(msg, name), qos_profile_sensor_data)
            self.create_subscription(Imu, '/imu', self.imu, qos_profile_sensor_data)
            self.create_subscription(LaserScan, '/scan', self.scan, qos_profile_sensor_data)
            self.create_subscription(Odometry, '/localization/ekf_wheel', self.variance, qos_profile_sensor_data)
            durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(String, '/localization/slip_status', self.status, durable)
            self.create_subscription(Path, '/sta_controller/desired_path', self.reference, durable)
            self.create_subscription(Path, '/sta_controller/actual_path', lambda msg: self.model.controller_path(len(msg.poses)), durable)
            self.create_timer(.5, self.draw)
            self.get_logger().info('Read-only method dashboard: visualization markers only; no robot commands or parameter changes.')

        @staticmethod
        def stamp(msg):
            return msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9

        def odometry(self, msg, name):
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            covariance = [[msg.pose.covariance[0], msg.pose.covariance[1]],
                          [msg.pose.covariance[6], msg.pose.covariance[7]]]
            self.model.odometry(name, self.stamp(msg), time.monotonic(), p.x, p.y, yaw,
                                msg.twist.twist.linear.x, covariance if name == 'fused' else None)

        def imu(self, msg):
            if finite(msg.angular_velocity.z):
                self.model.streams['imu'].update(self.stamp(msg), time.monotonic(), gyro=msg.angular_velocity.z)

        def scan(self, msg):
            valid = sum(math.isfinite(r) and msg.range_min <= r <= msg.range_max for r in msg.ranges)
            self.model.streams['scan'].update(self.stamp(msg), time.monotonic(), valid=valid, total=len(msg.ranges))

        def variance(self, msg):
            self.model.wheel_variance(self.stamp(msg), time.monotonic(), msg.twist.covariance[0])

        def status(self, msg):
            try:self.model.slip_status(json.loads(msg.data), time.monotonic())
            except (ValueError, TypeError, KeyError):pass

        def reference(self, msg):
            self.model.reference([(p.pose.position.x, p.pose.position.y) for p in msg.poses])

        def draw(self):
            stamp = self.get_clock().now()
            self.output.publish(to_markers(self.model.draw(stamp.nanoseconds*1e-9, time.monotonic()), self.frame, stamp.to_msg()))

    rclpy.init(args=args);node = Dashboard()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__ == '__main__':
    main()
