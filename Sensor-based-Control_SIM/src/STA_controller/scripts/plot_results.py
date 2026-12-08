#!/usr/bin/env python3
"""Plot measured CSV data and calculate time-weighted tracking statistics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--title', default='Gazebo figure-eight tracking (odometry frame)')
    parser.add_argument('--gains', default='')
    parser.add_argument('--single', action='store_true', help='Only the main trajectory PNG and metrics')
    args = parser.parse_args()
    data = np.genfromtxt(args.csv, delimiter=',', names=True)
    if data.size < 2:
        parser.error('At least two CSV samples are required')
    output = args.output or args.csv.with_suffix('')
    output.mkdir(parents=True, exist_ok=True)
    t = data['elapsed']
    if not np.all(np.diff(t) > 0) or not all(np.all(np.isfinite(data[k])) for k in data.dtype.names):
        parser.error('CSV has non-finite values or non-increasing timestamps')
    metrics = {'samples': int(data.size), 'duration_s': float(t[-1]-t[0]),
               'mean_control_dt_s': float(np.mean(data['dt'])),
               'min_control_dt_s': float(np.min(data['dt'])),
               'max_control_dt_s': float(np.max(data['dt'])),
               'velocity_limited_fraction': float(np.mean(data['velocity_limited'])),
               'rate_limited_fraction': float(np.mean(data['rate_limited']))}
    position_error = np.hypot(data['xd']-data['x'], data['yd']-data['y'])
    for key, values in [('position_m', position_error), ('e1_m', data['e1']),
                        ('e2_m', data['e2']), ('e3_rad', data['e3'])]:
        metrics[key] = {'rms': float(np.sqrt(np.trapz(values**2, t)/(t[-1]-t[0]))),
                        'max_abs': float(np.max(np.abs(values))), 'final': float(values[-1])}
    metrics['command_peak'] = {k: float(np.max(np.abs(data[k]))) for k in ('v_cmd', 'omega_cmd')}
    metrics['odom_max_age_s'] = float(np.max(data['odom_age']))
    (output/'metrics.json').write_text(json.dumps(metrics, indent=2))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(data['xd'], data['yd'], '--', label='Desired reference')
    ax.plot(data['x'], data['y'], label='Native odometry estimate' if args.single else 'Measured odometry', linewidth=1)
    ax.scatter([data['x'][0]], [data['y'][0]], label='Start', s=35, color='green')
    ax.scatter([data['x'][-1]], [data['y'][-1]], label='End', s=45, marker='x', color='red')
    caption = f"Odometry tracking RMSE: {metrics['position_m']['rms']:.4f} m"
    if args.gains:caption += '\n'+args.gains
    ax.set(xlabel='x [m]', ylabel='y [m]', title=args.title+'\n'+caption)
    ax.axis('equal'); ax.grid(True); ax.legend(); fig.tight_layout()
    fig.savefig(output/'01_trajectory.png', dpi=160); plt.close(fig)
    if args.single:
        print(json.dumps(metrics, indent=2))
        return
    specs = [
        ('02_longitudinal_error.png', [('e1', 'e1')], 'Longitudinal error [m]'),
        ('03_lateral_error.png', [('e2', 'e2')], 'Lateral error [m]'),
        ('04_heading_error.png', [('e3', 'e3')], 'Heading error [rad]'),
        ('05_linear_velocity.png', [('v_ref', 'Reference'), ('v_raw', 'Raw STA'),
                                    ('v_cmd', 'Published'), ('v_measured', 'Odometry')], 'Linear velocity [m/s]'),
        ('06_angular_velocity.png', [('omega_ref', 'Reference'), ('omega_raw', 'Raw STA'),
                                     ('omega_cmd', 'Published'), ('omega_measured', 'Odometry')], 'Angular velocity [rad/s]'),
        ('07_sliding_surfaces.png', [('sigma1', 'sigma1 [m]'), ('sigma2', 'sigma2 [rad]')], 'Sliding surfaces'),
    ]
    for filename, fields, ylabel in specs:
        fig, ax = plt.subplots(figsize=(9, 3.5))
        for field, label in fields:
            ax.plot(t, data[field], label=label, linewidth=0.8)
        ax.set(xlabel='Elapsed simulation time [s]', ylabel=ylabel)
        ax.grid(True); ax.legend(); fig.tight_layout()
        fig.savefig(output/filename, dpi=160); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
