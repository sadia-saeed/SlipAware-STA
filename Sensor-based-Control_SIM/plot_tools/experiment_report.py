#!/usr/bin/env python3
"""Annotated PNG reports, real-time dashboards and MP4 replays of CSV logs.

Read-only observer: no ROS imports, subscriptions, or robot commands.
"""
import argparse
import csv
from io import StringIO
import json
import math
import os
import re
from pathlib import Path
import time

os.environ.setdefault('MPLCONFIGDIR', '/tmp/sta_experiment_matplotlib')
import numpy as np

from plot_tracking import WORKSPACE, full_reference, latest_csv, load_json, moving_rms, prepare_output

BLUE, ORANGE, RED, GREEN, PURPLE, TEAL = '#2463a6', '#d97706', '#c62828', '#12804a', '#7b3fa1', '#008b8b'


def read_csv(path, live=False):
    content = Path(path).read_text()
    if live:
        content = content[:content.rfind('\n')+1]
    rows = list(csv.DictReader(StringIO(content)))
    if not rows:
        return None
    result = {}
    for key in rows[0]:
        if key == 'recovery_phase' or key == 'phase':
            result[key] = np.array([r[key] for r in rows], dtype=object)
        else:
            result[key] = np.array([float(r[key]) if r.get(key, '').strip() else np.nan for r in rows])
    if np.any(np.diff(result['elapsed']) <= 0):
        raise ValueError(f'Timestamps are not increasing: {path}')
    return result


def wrap(values):
    return np.arctan2(np.sin(values), np.cos(values))


def status_label(status):
    if status.get('fault'):
        return 'Fault: '+status['fault']
    if status.get('completed'):
        return 'Completed'
    if status.get('interrupted'):
        return 'Interrupted before reference completion'
    return 'Run in progress' if not status else 'Stopped without completion'


def polyline_distance(x, y, reference):
    """Distance to the full sampled reference polyline, including endpoints."""
    curve = np.column_stack(reference)
    if len(curve) < 2:
        return np.full(len(x), np.nan)
    segments = np.diff(curve, axis=0)
    length2 = np.sum(segments**2, axis=1)
    result = np.empty(len(x))
    for first in range(0, len(x), 64):
        points = np.column_stack((x[first:first+64], y[first:first+64]))
        difference = points[:, None, :]-curve[None, :-1, :]
        fraction = np.clip(np.sum(difference*segments, axis=2)/np.maximum(length2, 1e-20), 0., 1.)
        distance2 = np.sum((difference-fraction[:, :, None]*segments)**2, axis=2)
        result[first:first+len(points)] = np.sqrt(np.min(distance2, axis=1))
    return result


def build_signals(d):
    ex, ey = d['xd']-d['x'], d['yd']-d['y']
    c, s = np.cos(d['theta']), np.sin(d['theta'])
    cr, sr = np.cos(d['theta_d']), np.sin(d['theta_d'])
    signals = dict(x_error=ex, y_error=ey, heading_error=wrap(d['theta_d']-d['theta']),
                   position_error=np.hypot(ex, ey),
                   e1=d.get('e1', c*ex+s*ey), e2=d.get('e2', -s*ex+c*ey),
                   e3=d.get('e3', wrap(d['theta_d']-d['theta'])),
                   along_error=cr*ex+sr*ey, cross_error=-sr*ex+cr*ey,
                   v_reference_error=d['v_ref']-d['v_measured'],
                   omega_reference_error=d['omega_ref']-d['omega_measured'],
                   v_command_error=d['v_cmd']-d['v_measured'],
                   omega_command_error=d['omega_cmd']-d['omega_measured'])
    if 'v_raw' in d:
        signals['v_limit_difference'] = d['v_cmd']-d['v_raw']
        signals['omega_limit_difference'] = d['omega_cmd']-d['omega_raw']
    return signals


class Experiment:
    def __init__(self, path, live=False):
        self.path = Path(path)
        self.metadata = load_json(self.path.with_suffix('.json'))
        try:
            self.status = load_json(self.path.with_suffix('.status.json'))
        except json.JSONDecodeError:
            if not live:
                raise
            self.status = {}
        self.data = read_csv(self.path, live)
        ap = self.path.with_name('approach_'+self.path.name.removeprefix('sta_'))
        self.approach = read_csv(ap, live) if ap.exists() else None
        if self.data is None and self.approach is None:
            raise ValueError('No complete logged samples yet')
        d, a = self.data, self.approach
        if a is not None and d is not None and 'sim_time' in a and 'sim_time' in d:
            origin = a['sim_time'][0]
            self.offset = float(d['sim_time'][0]-d['elapsed'][0]-origin)
            self.approach_t = a['sim_time']-origin
        elif a is not None:
            self.approach_t = a['elapsed']-a['elapsed'][0]
            self.offset = float(self.approach_t[-1])
        else:
            self.approach_t = np.array([])
            self.offset = 0.
        self.t = d['elapsed']+self.offset if d is not None else np.array([])
        self.end = float(self.t[-1]) if len(self.t) else float(self.approach_t[-1])
        self.reference = full_reference(d, self.metadata)
        initial = a if a is not None else d
        self.initial = (float(initial['x'][0]), float(initial['y'][0]))
        self.reference_start = tuple(float(v[0]) for v in self.reference) if len(self.reference[0]) else self.initial
        self.signals = build_signals(d) if d is not None else {}
        if d is not None:
            self.signals['nearest_path_distance'] = polyline_distance(d['x'], d['y'], self.reference)
        self.events = self._events()

    def event_time(self, logical_elapsed):
        d = self.data
        if d is None:
            return self.offset+logical_elapsed
        paused = d.get('feedback_paused_seconds', np.zeros(len(self.t)))
        progress = d['elapsed']-(paused-paused[0])
        return float(np.interp(logical_elapsed, progress, self.t))

    def pose_at(self, when, reference=False):
        d = self.data
        i = int(np.argmin(abs(self.t-when)))
        return tuple(float(d[k][i]) for k in (('xd', 'yd') if reference else ('x', 'y')))

    def _events(self):
        if self.data is None:
            return []
        raw = list(self.status.get('tracking_error_events', []))
        raw += [e for e in self.status.get('recovery_events', []) if e['reason'] != 'finish_alignment']
        if not raw and not self.status:
            flag = self.data.get('tracking_deviation', np.zeros(len(self.t)))
            starts = np.flatnonzero((flag > .5) & np.r_[True, flag[:-1] <= .5])
            for i in starts:
                stops = np.flatnonzero((np.arange(len(flag)) > i) & (flag <= .5))
                raw.append(dict(reason='live_detected_deviation', started_elapsed=float(self.data['elapsed'][i]),
                    live_start_experiment=float(self.t[i]),
                    live_end_experiment=float(self.t[stops[0]]) if len(stops) else None, recovered=False))
        events = []
        for n, item in enumerate(sorted(raw, key=lambda e: e['started_elapsed']), 1):
            start = item.get('live_start_experiment', self.event_time(item['started_elapsed']))
            end = self.event_time(item['ended_elapsed']) if item.get('recovered') else None
            entry = self.event_time(item['first_entry_elapsed']) if 'first_entry_elapsed' in item else None
            events.append(dict(number=n, start=start, end=end, entry=entry, provisional_end=item.get('live_end_experiment'),
                departure=self.pose_at(start), recovery=self.pose_at(end) if end is not None else None,
                target=self.pose_at(start, True), reference_recovery=item.get('rejoined_reference_pose', item.get('target_pose')),
                reason=item['reason'], recovered=bool(item.get('recovered')), raw=item))
        return events


ERRORS = [
    ('x_error', 'Global x error', 'm', 'x_ref - x'),
    ('y_error', 'Global y error', 'm', 'y_ref - y'),
    ('heading_error', 'Wrapped heading error', 'rad', 'wrap(theta_ref - theta)'),
    ('position_error', 'Position error magnitude', 'm', 'sqrt(x_error^2 + y_error^2)'),
    ('nearest_path_distance', 'Distance to nearest part of the full planned curve', 'm', 'Minimum distance to the 1500-sample reference polyline; any branch'),
    ('e1', 'Body longitudinal error e1', 'm', 'Logged body-forward position error'),
    ('e2', 'Body lateral error e2', 'm', 'Logged body-left position error'),
    ('e3', 'Body heading error e3', 'rad', 'Logged wrapped heading error; same definition as heading_error'),
    ('along_error', 'Reference-tangent position error', 'm', 'cos(theta_ref)*x_error + sin(theta_ref)*y_error'),
    ('cross_error', 'Reference-normal position error', 'm', '-sin(theta_ref)*x_error + cos(theta_ref)*y_error'),
    ('v_reference_error', 'Linear reference velocity error', 'm/s', 'v_ref - v_measured'),
    ('omega_reference_error', 'Angular reference velocity error', 'rad/s', 'omega_ref - omega_measured'),
    ('v_command_error', 'Linear command following error', 'm/s', 'v_cmd - v_measured'),
    ('omega_command_error', 'Angular command following error', 'rad/s', 'omega_cmd - omega_measured'),
    ('v_limit_difference', 'Linear command limiting difference', 'm/s', 'v_cmd - v_raw'),
    ('omega_limit_difference', 'Angular command limiting difference', 'rad/s', 'omega_cmd - omega_raw'),
]


def decorate_time(ax, run, compact=False):
    ax.grid(alpha=.22)
    ax.axhline(0, color='0.5', lw=.6, zorder=0)
    if run.offset > .1:
        ax.axvspan(0, run.offset, color=ORANGE, alpha=.06, label=None if compact else 'Approach (tracking errors not logged)')
    if not compact:
        ax.axvline(0, color=PURPLE, ls=':', lw=.9, label='Initial logged pose')
    ax.axvline(run.offset, color=GREEN, ls='--', lw=.9, label=None if compact else 'Tracking start S')
    for event in run.events:
        n = event['number']
        ax.axvspan(event['start'], event['end'] or run.end, color=RED, alpha=.055)
        ax.axvline(event['start'], color=RED, ls='--', lw=.9, label=None if compact else f'D{n}: deviation')
        if event['entry'] is not None:
            ax.axvline(event['entry'], color=TEAL, ls=':', lw=.85, label=None if compact else f'E{n}: first tolerance entry')
        if event['end'] is not None:
            ax.axvline(event['end'], color=GREEN, ls='-.', lw=.9, label=None if compact else f'R{n}: confirmed recovery')
    if run.status:
        ax.axvline(run.end, color='black', ls=':', lw=.8, label=None if compact else 'Final logged pose F')
    ax.set_xlim(0, max(1., run.end*1.015))
    ax.set_xlabel('Experiment time since first logged pose (s)')


def spatial_markers(ax, run, until=None, annotate=True):
    now = run.end if until is None else until
    def point(xy, marker, color, label, tag, offset):
        ax.scatter(*xy, marker=marker, color=color, edgecolors='white' if marker not in ('x', '+') else None,
                   linewidths=.8, s=70 if marker != '*' else 125, label=label, zorder=7)
        if annotate:
            ax.annotate(tag, xy, xytext=offset, textcoords='offset points', fontsize=8,
                        color=color, arrowprops=dict(arrowstyle='-', color=color, lw=.6),
                        bbox=dict(boxstyle='round,pad=.18', fc='white', ec='none', alpha=.85))
    point(run.initial, 's', PURPLE, 'Initial logged pose I', 'I', (-22, 15))
    point(run.reference_start, '*', 'black', 'Fixed reference start P', 'P', (16, -25))
    if run.data is not None and now >= run.offset:
        point((run.data['x'][0], run.data['y'][0]), 'o', GREEN, 'Actual tracking start S', 'S', (-35, -18))
    for event in run.events:
        n = event['number']
        if now >= event['start']:
            point(event['departure'], 'X', RED, f'D{n}: deviation detected', f'D{n}', (-24, 22+5*(n % 2)))
            point(event['target'], 'D', ORANGE, f'T{n}: reference target at detection', f'T{n}', (20, 35))
        if event['entry'] is not None and now >= event['entry']:
            point(run.pose_at(event['entry']), '.', TEAL, f'E{n}: first tolerance entry', f'E{n}', (-35, -28))
        if event['end'] is not None and now >= event['end']:
            point(event['recovery'], '^', GREEN, f'R{n}: confirmed recovery', f'R{n}', (20, -15))
        if event.get('provisional_end') is not None and now >= event['provisional_end']:
            point(run.pose_at(event['provisional_end']), '^', ORANGE, f'C{n}: capture ended; status pending', f'C{n}', (20, -15))
    if run.status and now >= run.end and run.data is not None:
        point((run.data['x'][-1], run.data['y'][-1]), 'x', 'black', 'Final logged pose F', 'F', (24, 14))


def trajectory_plot(run, output):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.plot(*run.reference, '--', c='black', lw=1.2, label='Full planned reference')
    if run.approach is not None:
        ax.plot(run.approach['x'], run.approach['y'], c=ORANGE, lw=1.6, label='Approach to reference start')
    d = run.data
    ax.plot(d['x'], d['y'], c=BLUE, lw=1.4, label='Robot path (odometry)')
    for event in run.events:
        band = (run.t >= event['start']) & (run.t <= (event['end'] or run.end))
        ax.plot(d['x'][band], d['y'][band], c=RED, lw=2.1, alpha=.7,
                label='Recovery path' if event['number'] == 1 else None)
    # Arrows give the direction of traversal, including through the crossing.
    for i in np.linspace(0, len(d['x'])-2, min(12, len(d['x'])-1), dtype=int):
        j = min(i+max(1, len(d['x'])//250), len(d['x'])-1)
        ax.annotate('', (d['x'][j], d['y'][j]), (d['x'][i], d['y'][i]),
                    arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.0))
    spatial_markers(ax, run)
    ax.set(xlabel='x in odom frame (m)', ylabel='y in odom frame (m)',
           title=f'2D trajectory and all recovery events\n{run.path.stem}\n{status_label(run.status)}')
    ax.set_aspect('equal', adjustable='datalim'); ax.grid(alpha=.22)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.tight_layout(); fig.savefig(output/'01_trajectory_all_events.png', dpi=180); plt.close(fig)
    for event in run.events:
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.plot(*run.reference, '--', c='black', lw=1, label='Planned reference')
        band = (run.t >= event['start']-1.) & (run.t <= (event['end'] or run.end)+1.)
        ax.plot(d['x'][band], d['y'][band], c=BLUE, label='Robot path around this event')
        spatial_markers(ax, run)
        x, y = d['x'][band], d['y'][band]
        margin = max(.04, .15*max(np.ptp(x), np.ptp(y)))
        ax.set_xlim(x.min()-margin, x.max()+margin); ax.set_ylim(y.min()-margin, y.max()+margin)
        seconds = event['raw'].get('recovery_seconds')
        duration = f'{seconds:.3f} s confirmed recovery' if seconds is not None else 'Not confirmed recovered'
        ax.set(xlabel='x in odom frame (m)', ylabel='y in odom frame (m)',
               title=f'D{event["number"]} to R{event["number"]}: {duration}\n{run.path.stem}')
        ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.22)
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)
        fig.tight_layout(); fig.savefig(output/f'event_{event["number"]:02d}_recovery_zoom.png', dpi=180); plt.close(fig)


def save_report(run, output):
    import matplotlib.pyplot as plt
    output = prepare_output(output)
    if run.data is None or len(run.t) < 2:
        raise ValueError('At least two tracking samples are required for a report')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    trajectory_plot(run, output)
    manifest = []
    def chart(filename, title, unit, curves, formula='', ylim=None, note=None):
        fig, ax = plt.subplots(figsize=(12, 5))
        for values, label, style in curves:
            ax.plot(run.t, values, style, lw=1., label=label)
        decorate_time(ax, run)
        ax.set(ylabel=unit, title=title+'\n'+run.path.stem)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if note:
            ax.text(.01, .98, note, transform=ax.transAxes, va='top', fontsize=8,
                    bbox=dict(fc='white', ec='0.8', alpha=.9))
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.20), ncol=4, fontsize=8)
        fig.tight_layout(); fig.savefig(output/filename, dpi=170); plt.close(fig)
        manifest.append(dict(file=filename, title=title, unit=unit, formula=formula))
    d = run.data
    omega_range = 2*max(1., run.metadata.get('parameters', {}).get('max_angular_velocity', 1.2))
    for number, key in enumerate(('x', 'y', 'theta'), 2):
        desired, actual = d['theta_d'], d['theta']
        if key == 'theta':
            desired = np.unwrap(desired); actual = desired-run.signals['heading_error']
        else:
            desired, actual = d[key+'d'], d[key]
        chart(f'{number:02d}_{key}_reference_actual.png', f'{key}: reference and actual odometry',
              'rad' if key == 'theta' else 'm', [(desired, 'Reference', 'k--'), (actual, 'Actual odometry', '-')])
    number = 5
    stats = {}
    for key, title, unit, formula in ERRORS:
        if key not in run.signals:
            continue
        values = run.signals[key]
        chart(f'{number:02d}_{key}.png', title, unit, [(values, title, '-')], formula)
        if key.startswith('omega_') and np.nanmax(abs(values)) > omega_range:
            chart(f'{number:02d}_{key}_zoom.png', title+' (operating-range zoom)', unit,
                  [(values, title, '-')], formula, (-omega_range, omega_range),
                  'Zoom only: recorded spikes outside this range remain in the full-scale plot and CSV.')
        valid = np.isfinite(values)
        if valid.all():
            stats[key] = dict(rms=float(np.sqrt(np.trapz(values**2, run.t)/(run.t[-1]-run.t[0]))),
                              peak_absolute=float(np.max(np.abs(values))), final=float(values[-1]), unit=unit)
        number += 1
    chart(f'{number:02d}_heading_error_degrees.png', 'Wrapped heading error', 'degrees',
          [(np.degrees(run.signals['heading_error']), 'Heading error', '-')]); number += 1
    for keys, unit, name in [(('v_ref', 'v_raw', 'v_cmd', 'v_measured'), 'm/s', 'linear_velocity'),
                             (('omega_ref', 'omega_raw', 'omega_cmd', 'omega_measured'), 'rad/s', 'angular_velocity')]:
        labels = ('Reference', 'Unconstrained controller output', 'Published command', 'Measured odometry')
        chart(f'{number:02d}_{name}.png', name.replace('_', ' ').title(), unit,
              [(d[k], label, style) for k, label, style in zip(keys, labels, ('k--', ':', '-', '-.')) if k in d]); number += 1
        if name == 'angular_velocity':
            chart('angular_velocity_operating_range.png', 'Angular velocity (operating-range zoom)', unit,
                  [(d[k], label, style) for k, label, style in zip(keys, labels, ('k--', ':', '-', '-.')) if k in d],
                  ylim=(-omega_range, omega_range), note='Recorded outliers are retained in the full-scale plot and CSV.')
    for key, unit, title in [('sigma1', 'm', 'Longitudinal sliding surface sigma1'),
                             ('sigma2', 'rad', 'Angular sliding surface sigma2'),
                             ('z1', 'm/s', 'STA longitudinal integral state z1'),
                             ('z2', 'rad/s', 'STA angular integral state z2'),
                             ('u1', 'm/s', 'STA longitudinal control term u1'),
                             ('u2', 'rad/s', 'STA angular control term u2'),
                             ('odom_age', 's', 'Odometry age'), ('dt', 's', 'Control sample interval'),
                             ('reference_elapsed', 's of reference phase', 'Selected reference progress'),
                             ('completed_path_phase', 's of reference phase', 'Completed path progress'),
                             ('rejoin_phase_floor', 's of reference phase', 'Forward recovery phase floor'),
                             ('velocity_limited', '0 or 1', 'Velocity limit active'),
                             ('rate_limited', '0 or 1', 'Acceleration limit active')]:
        if key in d:
            chart(f'{number:02d}_{key}.png', title, unit, [(d[key], title+' (gaps mean not active)', '-')]); number += 1
    for key in ('x_error', 'y_error', 'heading_error', 'position_error', 'e1', 'e2'):
        times, rms = moving_rms(run.t, run.signals[key], 1.)
        aligned = np.full(len(run.t), np.nan)
        aligned[np.searchsorted(run.t, times)] = rms
        chart(f'{number:02d}_{key}_moving_rms.png', f'{key}: 1 s moving RMS', stats[key]['unit'], [(aligned, '1 s time-weighted RMS', '-')]); number += 1
    if run.approach is not None:
        fig, ax = plt.subplots(figsize=(10, 5))
        ap = run.approach
        if 'distance' in ap:
            ax.plot(run.approach_t, ap['distance'], label='Distance to fixed start (m)')
        if 'heading_error' in ap:
            right = ax.twinx(); right.plot(run.approach_t, ap['heading_error'], c=ORANGE, label='Approach heading error (rad)')
            right.set_ylabel('Heading error (rad)'); right.legend(loc='upper right')
        ax.set(xlabel='Experiment time (s)', ylabel='Distance to fixed start (m)', title='Initial approach errors')
        ax.legend(loc='upper left'); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(output/'approach_errors.png', dpi=170); plt.close(fig)
    dashboard = Dashboard(run)
    dashboard.update(run.end)
    dashboard.fig.savefig(output/'all_errors_dashboard.png', dpi=150)
    plt.close(dashboard.fig)
    event_rows = []
    for e in run.events:
        raw = e['raw']
        event_rows.append(dict(event=e['number'], reason=e['reason'], deviation_experiment_s=e['start'],
            recovery_experiment_s=e['end'], recovered=e['recovered'],
            first_entry_seconds=raw.get('first_entry_seconds'), recovery_seconds=raw.get('recovery_seconds'),
            departure_reference_phase=raw.get('departure_reference_elapsed', raw.get('reference_elapsed')),
            rejoined_reference_phase=raw.get('rejoined_reference_elapsed', raw.get('reference_elapsed_end')),
            peak_position_error_m=raw.get('peak_position_error_m'), peak_heading_error_rad=raw.get('peak_heading_error_rad')))
    with (output/'events.csv').open('w', newline='') as handle:
        fields = list(event_rows[0]) if event_rows else ['event', 'recovered']
        writer = csv.DictWriter(handle, fields); writer.writeheader(); writer.writerows(event_rows)
    with (output/'derived_errors.csv').open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['experiment_time_s', 'tracking_elapsed_s', *run.signals])
        writer.writerows(zip(run.t, d['elapsed'], *run.signals.values()))
    spikes = np.flatnonzero(abs(d['omega_measured']) > omega_range)
    with (output/'angular_velocity_spikes.csv').open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['experiment_time_s', 'tracking_elapsed_s', 'recorded_omega_rad_s'])
        writer.writerows((run.t[i], d['elapsed'][i], d['omega_measured'][i]) for i in spikes)
    metrics = dict(source_csv=str(run.path.resolve()), measurement='Native odometry; no independent position ground truth',
        experiment_duration_s=run.end, tracking_start_experiment_s=run.offset,
        time_axis='Seconds since the first logged approach pose; tracking time shifted by measured ROS timestamps',
        errors=stats, events=event_rows, recorded_path_recovery_metrics=run.status.get('path_recovery_metrics'),
        missing_diagnostics='Blank STA values remain NaN/gaps during auxiliary recovery control',
        event_marker_positions='Nearest logged robot pose to each event time; T is the logged reference target at detection',
        first_entry='E is first tolerance entry; R is confirmed recovery after the configured continuous interval',
        blower_timing='D marks measured deviation detection; physical blower on/off times are not logged',
        reference_error='Errors use the logged selected reference, which can resynchronize during path capture',
        angular_velocity_zoom=dict(range_rad_s=[-omega_range, omega_range], outside_range_samples=len(spikes),
            note='All raw measurements are retained; dashboard angular panels are zoomed for readability'),
        plots=manifest)
    (output/'metrics.json').write_text(json.dumps(metrics, indent=2))
    return metrics


class Dashboard:
    def __init__(self, run, figure=None):
        import matplotlib.pyplot as plt
        self.run = run
        self.fig = figure if figure is not None else plt.figure(figsize=(16, 12), dpi=80)
        if figure is not None:
            self.fig.clear()
        gs = self.fig.add_gridspec(4, 3)
        self.fig.subplots_adjust(left=.065, right=.95, bottom=.13, top=.93, wspace=.42, hspace=.65)
        self.path_ax = self.fig.add_subplot(gs[:2, 0])
        ax = self.path_ax
        ax.plot(*run.reference, 'k--', lw=.9, label='Planned reference')
        self.approach_line, = ax.plot([], [], c=ORANGE, label='Approach')
        self.path_line, = ax.plot([], [], c=BLUE, label='Robot odometry')
        self.robot, = ax.plot([], [], 'o', c=BLUE, ms=6, label='Current robot')
        self.target, = ax.plot([], [], 'o', mfc='none', mec=ORANGE, ms=7, label='Current reference target')
        self.heading_line, = ax.plot([], [], c='black', lw=1.)
        ax.set(xlabel='x (m)', ylabel='y (m)', title='2D path and events')
        xs = np.r_[run.reference[0], run.initial[0]]; ys = np.r_[run.reference[1], run.initial[1]]
        if run.data is not None:
            xs = np.r_[xs, run.data['x']]; ys = np.r_[ys, run.data['y']]
        ax.set_xlim(xs.min()-.12, xs.max()+.12); ax.set_ylim(ys.min()-.12, ys.max()+.12)
        ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.2)
        previous = set(ax.collections)
        spatial_markers(ax, run, annotate=False)
        self.marker_artists = [a for a in ax.collections if a not in previous]
        self.marker_births = []
        for artist in self.marker_artists:
            label, born = artist.get_label(), 0.
            match = re.match(r'([DTERC])(\d+):', label)
            if match:
                event = run.events[int(match[2])-1]
                born = event['start'] if match[1] in 'DT' else event['entry'] if match[1] == 'E' else event['provisional_end'] if match[1] == 'C' else event['end']
            elif label.startswith('Actual tracking'):
                born = run.offset
            elif label.startswith('Final logged'):
                born = run.end
            self.marker_births.append(born)
        handles, labels = ax.get_legend_handles_labels()
        self.fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .025), ncol=4, fontsize=6)
        self.ax_specs = [
            (gs[0, 1], 'Global coordinate errors', 'm', [('x_error', 'x_ref - x'), ('y_error', 'y_ref - y')]),
            (gs[0, 2], 'Body position errors', 'm', [('e1', 'e1 longitudinal'), ('e2', 'e2 lateral')]),
            (gs[1, 1], 'Heading error', 'rad', [('heading_error', 'e_theta = e3')]),
            (gs[1, 2], 'Position and reference-frame errors', 'm', [('position_error', 'Target distance'), ('nearest_path_distance', 'Nearest curve distance'), ('cross_error', 'Normal error'), ('along_error', 'Tangent error')]),
            (gs[2, 0], 'Linear velocity', 'm/s', [('v_ref', 'Reference'), ('v_cmd', 'Published'), ('v_measured', 'Measured')]),
            (gs[2, 1], 'Angular velocity', 'rad/s', [('omega_ref', 'Reference'), ('omega_cmd', 'Published'), ('omega_measured', 'Measured')]),
            (gs[2, 2], 'STA sliding surfaces (gaps: capture)', 'sigma1 (m)', [('sigma1', 'sigma1 (m)')]),
            (gs[3, 0], 'Linear velocity errors', 'm/s', [('v_reference_error', 'Reference - measured'), ('v_command_error', 'Published - measured')]),
            (gs[3, 1], 'Angular velocity errors', 'rad/s', [('omega_reference_error', 'Reference - measured'), ('omega_command_error', 'Published - measured')]),
            (gs[3, 2], 'Selected reference progress', 'phase (s)', [('reference_elapsed', 'Selected phase')]),
        ]
        self.lines = []
        for cell, title, unit, specs in self.ax_specs:
            axis = self.fig.add_subplot(cell)
            axis.set(title=title, ylabel=unit)
            for key, label in specs:
                values = run.signals.get(key, (run.data or {}).get(key))
                if values is not None:
                    line, = axis.plot([], [], lw=.9, label=label)
                    self.lines.append((line, values))
            if title.startswith('STA') and run.data is not None and 'sigma2' in run.data:
                second = axis.twinx(); second.set_ylabel('sigma2 (rad)', fontsize=8)
                line, = second.plot([], [], c=ORANGE, lw=.9, label='sigma2 (rad)')
                self.lines.append((line, run.data['sigma2']))
                self._limits(second, [run.data['sigma2']]); second.set_xlim(0, max(run.end, 1.))
                second.legend(loc='lower right', fontsize=6)
            values = [val for line, val in self.lines if line.axes is axis]
            self._limits(axis, values)
            if title in ('Angular velocity', 'Angular velocity errors'):
                bound = 2*max(1., run.metadata.get('parameters', {}).get('max_angular_velocity', 1.2))
                outliers = sum(np.count_nonzero(abs(v) > bound) for v in values)
                axis.set_ylim(-bound, bound)
                if outliers:
                    axis.text(.02, .03, f'Zoom: {outliers} recorded values outside range; see raw PNGs',
                              transform=axis.transAxes, fontsize=5.5, color=RED)
            decorate_time(axis, run, compact=True)
            axis.legend(loc='upper right', fontsize=6)
            axis.tick_params(labelsize=7); axis.title.set_fontsize(9); axis.xaxis.label.set_fontsize(7); axis.yaxis.label.set_fontsize(8)
            self.cursor = getattr(self, 'cursor', [])
            self.cursor.append(axis.axvline(0, color='0.25', lw=.8))
        self.title = self.fig.suptitle('', fontsize=12)
        self.fig.supxlabel('D: detected deviation | E: first tolerance entry | R: confirmed recovery | odometry-based log replay', y=.005, fontsize=8)

    @staticmethod
    def _limits(ax, arrays):
        finite = [a[np.isfinite(a)] for a in arrays if np.any(np.isfinite(a))]
        if finite:
            data = np.concatenate(finite); lo, hi = min(0., data.min()), max(0., data.max())
            margin = max(1e-5, (hi-lo)*.12)
            ax.set_ylim(lo-margin, hi+margin)

    def update(self, when):
        run, d, ax = self.run, self.run.data, self.path_ax
        if run.approach is not None:
            mask = run.approach_t <= when
            self.approach_line.set_data(run.approach['x'][mask], run.approach['y'][mask])
            if mask.any() and (d is None or when < run.offset):
                self.robot.set_data([run.approach['x'][mask][-1]], [run.approach['y'][mask][-1]])
                x, y, heading = (run.approach[k][mask][-1] for k in ('x', 'y', 'theta'))
                self.heading_line.set_data([x, x+.06*np.cos(heading)], [y, y+.06*np.sin(heading)])
        idx = int(np.searchsorted(run.t, when, side='right'))
        if d is not None:
            self.path_line.set_data(d['x'][:idx], d['y'][:idx])
            if idx:
                self.robot.set_data([d['x'][idx-1]], [d['y'][idx-1]])
                self.target.set_data([d['xd'][idx-1]], [d['yd'][idx-1]])
                x, y, heading = (d[k][idx-1] for k in ('x', 'y', 'theta'))
                self.heading_line.set_data([x, x+.06*np.cos(heading)], [y, y+.06*np.sin(heading)])
            for line, values in self.lines:
                line.set_data(run.t[:idx], values[:idx])
        for artist, born in zip(self.marker_artists, self.marker_births):
            artist.set_visible(born is not None and when >= born)
        for cursor in getattr(self, 'cursor', []):
            cursor.set_xdata([when, when])
        phase = 'Approach to fixed start' if d is None or when < run.offset else 'Reference tracking'
        for event in run.events:
            if event['start'] <= when and (event['end'] is None or when < event['end']):
                phase = f'Recovery D{event["number"]} in progress'
                if event.get('provisional_end') is not None and when >= event['provisional_end']:
                    phase = f'Capture C{event["number"]} ended; final status pending'
        if run.status and when >= run.end:
            phase = status_label(run.status)
        self.title.set_text(f'{run.path.stem}  |  t = {when:6.2f} s  |  {phase}')
        return self.fig


def save_video(run, output, fps=10., speed=1.):
    import cv2
    import matplotlib.pyplot as plt
    cv2.setNumThreads(1)
    board = Dashboard(run)
    board.update(0.)
    dynamic = [board.approach_line, board.path_line, board.robot, board.target,
               board.heading_line, *board.marker_artists,
               *(line for line, values in board.lines), *board.cursor, board.title]
    for artist in dynamic:
        artist.set_animated(True)
    board.fig.canvas.draw()
    background = board.fig.canvas.copy_from_bbox(board.fig.bbox)
    width, height = board.fig.canvas.get_width_height()
    final_path = output/'experiment_replay.mp4'
    path = output/'experiment_replay.rendering.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError('MP4 encoder could not be opened')
    frames = max(2, int(math.ceil(run.end/speed*fps))+1)
    try:
        for n in range(frames):
            board.update(min(run.end, n*speed/fps))
            # Axes, legends and event guides are fixed. Repaint only changing
            # traces and markers, rather than laying out eleven axes per frame.
            board.fig.canvas.restore_region(background)
            for artist in dynamic:
                if artist.get_visible():
                    board.fig.draw_artist(artist)
            frame = np.asarray(board.fig.canvas.buffer_rgba())[:, :, :3]
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if n % 100 == 0:
                print(f'{run.path.stem}: video frame {n}/{frames}', flush=True)
    finally:
        writer.release(); plt.close(board.fig)
    cap = cv2.VideoCapture(str(path))
    valid, frame = cap.read()
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    if not valid or count != frames:
        raise RuntimeError(f'Video validation failed: expected {frames}, decoded {count}')
    path.replace(final_path)
    (output/'video.json').write_text(json.dumps(dict(file=final_path.name, frames=frames, fps=fps,
        width=width, height=height, playback_speed=speed, duration_s=frames/fps,
        content='Animated logged odometry and errors; not camera footage'), indent=2))
    print(f'Video saved and decoded: {final_path}', flush=True)


def observe(args):
    import matplotlib.pyplot as plt
    board, source, signature = None, None, None
    exports = {}
    # Opening a viewer must not recreate deliberately deleted results from
    # runs that were already closed before this observer started.
    historical = {p.resolve() for p in args.results_directory.glob('sta_*.status.json')}
    if args.csv is not None and args.csv.with_suffix('.status.json').exists():
        historical.add(args.csv.with_suffix('.status.json').resolve())
    if not args.headless:
        plt.ion()
    print('Read-only live dashboard. Close the window or press Ctrl+C to stop.', flush=True)
    try:
        while True:
            if board is not None and not args.headless and not plt.fignum_exists(board.fig.number):
                break
            path = args.csv or latest_csv(args.results_directory)
            if path:
                approach = path.with_name('approach_'+path.name.removeprefix('sta_'))
                new = (path, path.stat().st_size, approach.stat().st_size if approach.exists() else 0,
                       path.with_suffix('.status.json').stat().st_mtime_ns if path.with_suffix('.status.json').exists() else 0)
                if signature != new:
                    try:
                        run = Experiment(path, live=True)
                    except ValueError:
                        run = None
                    if run is not None:
                        # Rebuild on data changes so limits and newly detected
                        # events stay correct; the observer never touches ROS.
                        board = Dashboard(run, figure=board.fig if board is not None else None); board.update(run.end)
                        old_run = path.with_suffix('.status.json').resolve() in historical
                        output = (args.output or WORKSPACE/'plots')/path.stem
                        if not old_run:
                            output = prepare_output(output)
                            board.fig.savefig(output/'live_dashboard.png', dpi=100)
                        if not args.headless:
                            plt.show(block=False)
                        source, signature = path, new
                        if run.status and not old_run and not args.no_auto_export and (not args.once or args.video):
                            from export_results import queue_export
                            result = queue_export(path, output/'complete_report', fps=args.fps, speed=args.speed)
                            exports[path] = Path(result['output'])/'export_status.json'
                            print(f'Automatic result export: {result["state"]}; {result["output"]}', flush=True)
                if args.once and board is not None:
                    break
            for watched, status_path in list(exports.items()):
                from export_results import read_json
                result = read_json(status_path)
                if result.get('state') in ('complete', 'failed', 'skipped'):
                    print(f'Results {result["state"]}: {result.get("public_video") or result.get("reason")}; '
                          f'details: {status_path}', flush=True)
                    del exports[watched]
            if board is not None and not args.headless and not plt.fignum_exists(board.fig.number):
                break
            if args.headless:
                time.sleep(args.refresh)
            else:
                plt.pause(args.refresh)
    except KeyboardInterrupt:
        pass
    finally:
        if board is not None:
            plt.close(board.fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path)
    parser.add_argument('--results-directory', type=Path, default=WORKSPACE/'hardware_results')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--video', action='store_true', help='Export a synchronized animated MP4 replay')
    parser.add_argument('--video-only', action='store_true', help='Render the replay without regenerating PNGs')
    parser.add_argument('--fps', type=float, default=10.)
    parser.add_argument('--speed', type=float, default=1., help='Replay speed; 1 is real time')
    parser.add_argument('--live', action='store_true', help='Follow the newest CSV in a live dashboard')
    parser.add_argument('--no-auto-export', action='store_true', help='Live snapshots only; disable observer-triggered final export')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--once', action='store_true', help='Render one live snapshot and exit')
    parser.add_argument('--refresh', type=float, default=.5)
    args = parser.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in (args.fps, args.speed, args.refresh)):
        parser.error('fps, speed and refresh must be finite and positive')
    import matplotlib
    matplotlib.use('TkAgg' if args.live and not args.headless else 'Agg')
    if args.live:
        observe(args)
        return
    source = args.csv or latest_csv(args.results_directory)
    if source is None:
        parser.error('No sta_*.csv log found')
    run = Experiment(source)
    output = prepare_output(args.output or WORKSPACE/'plots'/source.stem/'complete_report')
    if args.video or args.video_only:
        from export_results import export_run
        export_run(source, output, force=True, video_only=args.video_only, fps=args.fps, speed=args.speed)
    else:
        save_report(run, output)
        print(f'PNGs and error/event tables saved: {output}', flush=True)


if __name__ == '__main__':
    main()
