#!/usr/bin/env python3
"""Read-only CSV observer and paper-style evaluation; no ROS or controller imports."""
import argparse
import csv
from io import StringIO
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('MPLCONFIGDIR', '/tmp/sta_tracking_matplotlib')
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
PAPER = 'https://doi.org/10.1016/j.conengprac.2022.105078'
FIELDS = ('elapsed', 'xd', 'yd', 'theta_d', 'x', 'y', 'theta',
          'v_ref', 'omega_ref', 'v_cmd', 'omega_cmd', 'v_measured', 'omega_measured')


def read_tracking(path, live=False, fields=FIELDS):
    """An actively written final CSV line is consumed only after its newline."""
    content = Path(path).read_text()
    if live:
        content = content[:content.rfind('\n') + 1]
    rows = list(csv.DictReader(StringIO(content)))
    if not rows:
        return None
    data = {key: np.array([float(row[key]) for row in rows]) for key in fields}
    if 'sim_time' in rows[0] and 'sim_time' not in data:
        data['sim_time'] = np.array([float(row['sim_time']) for row in rows])
    if not all(np.all(np.isfinite(value)) for value in data.values()):
        raise ValueError('CSV contains non-finite measurements')
    if np.any(np.diff(data['elapsed']) <= 0):
        raise ValueError('CSV elapsed timestamps must increase strictly')
    return data


def approach_path(source):
    return source.with_name('approach_' + source.name.removeprefix('sta_'))


def read_approach(source, live=False):
    path = approach_path(source)
    return read_tracking(path, live, fields=('elapsed', 'x', 'y', 'theta')) if path.exists() else None


def cumulative_distance(x, y):
    return np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]


def moving_rms(t, values, window=1.0):
    """Time-weighted RMS over full trailing windows, with no zero padding.

    Integrate the piecewise-linear squared samples, including the fractional
    interval at each window boundary. Irregular sample times are supported.
    """
    t, values = np.asarray(t), np.asarray(values)
    if not math.isfinite(window) or window <= 0:
        raise ValueError('RMS window must be positive and finite')
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError('RMS requires at least two increasing timestamps')
    squared = values ** 2
    integral = np.r_[0.0, np.cumsum(np.diff(t) * (squared[:-1] + squared[1:]) / 2)]
    valid = np.flatnonzero(t - t[0] >= window)
    left = t[valid] - window
    index = np.minimum(np.searchsorted(t, left, side='right') - 1, len(t) - 2)
    width = left - t[index]
    slope = (squared[index + 1] - squared[index]) / (t[index + 1] - t[index])
    left_integral = integral[index] + squared[index] * width + slope * width ** 2 / 2
    return t[valid], np.sqrt(np.maximum(0.0, (integral[valid] - left_integral) / window))


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def full_reference(data, metadata):
    """Recover the planned figure-eight transform from its first logged reference."""
    parameters = metadata.get('parameters', {})
    keys = ('trajectory_amplitude_x', 'trajectory_amplitude_y', 'trajectory_frequency')
    if not all(key in parameters for key in keys):
        return (data['xd'], data['yd']) if data is not None else ([], [])
    a, b, frequency = (float(parameters[key]) for key in keys)
    duration = float(metadata.get('duration', 2 * np.pi / frequency))
    fixed = metadata.get('fixed_start_pose')
    if fixed:
        t = np.linspace(0, duration, 1500)
        x = a * np.cos(frequency * t) - a
        y = b * np.sin(2 * frequency * t)
        c, s = np.cos(fixed[2] - np.pi/2), np.sin(fixed[2] - np.pi/2)
        return fixed[0] + c*x - s*y, fixed[1] + s*x + c*y
    if data is None:
        return [], []
    t0 = data['elapsed'][0]
    heading0 = np.arctan2(2 * b * frequency * np.cos(2 * frequency * t0),
                         -a * frequency * np.sin(frequency * t0))
    rotation = data['theta_d'][0] - heading0
    c, s = np.cos(rotation), np.sin(rotation)
    x0, y0 = a * np.cos(frequency * t0), b * np.sin(2 * frequency * t0)
    offset_x = data['xd'][0] - c * x0 + s * y0
    offset_y = data['yd'][0] - s * x0 - c * y0
    t = np.linspace(0, duration, 1500)
    x, y = a * np.cos(frequency * t), b * np.sin(2 * frequency * t)
    return offset_x + c * x - s * y, offset_y + s * x + c * y


def measures(data, window):
    t = data['elapsed']
    ex, ey = data['xd'] - data['x'], data['yd'] - data['y']
    etheta = np.arctan2(np.sin(data['theta_d'] - data['theta']),
                       np.cos(data['theta_d'] - data['theta']))
    position = np.hypot(ex, ey)
    distance = cumulative_distance(data['x'], data['y'])
    reference_distance = cumulative_distance(data['xd'], data['yd'])
    signals = dict(ex=ex, ey=ey, etheta=etheta, v=data['v_cmd'], omega=data['omega_cmd'])
    rolling = {key: moving_rms(t, value, window) for key, value in signals.items()}
    duration = t[-1] - t[0]
    summary = {
        'measurement_source': 'Native odometry estimate; no independent ground truth',
        'samples': len(t), 'logged_duration_s': float(duration),
        'odometry_distance_m': float(distance[-1]),
        'reference_distance_over_logged_interval_m': float(reference_distance[-1]),
        'start_to_end_displacement_m': float(np.hypot(data['x'][-1] - data['x'][0],
                                                      data['y'][-1] - data['y'][0])),
        'position_rmse_m': float(np.sqrt(np.trapz(position ** 2, t) / duration)),
        'position_max_m': float(position.max()), 'position_final_m': float(position[-1]),
        'whole_run_rms': {key: float(np.sqrt(np.trapz(value ** 2, t) / duration))
                          for key, value in signals.items()},
        'moving_rms_window_s': window,
        'moving_rms_statistics': {},
        'paper': PAPER,
        'rms_method': 'Trapezoidal integration of squared samples; full trailing windows only',
        'heading_error': 'Shortest signed angle, wrapped to [-pi, pi]',
        'distance_method': 'Sum of odometry XY segment lengths over logged samples; includes estimation noise',
    }
    for key, (times, values) in rolling.items():
        summary['moving_rms_statistics'][key] = ({
            'minimum': float(values.min()), 'maximum': float(values.max()),
            'time_weighted_mean': float(np.trapz(values, times) / (times[-1] - times[0]))
                                  if len(times) > 1 else float(values[0])
        } if len(values) else None)
    return summary, signals, rolling, position, distance, reference_distance


def prepare_output(path):
    path = Path(path).resolve()
    package = (WORKSPACE / 'src/STA_controller').resolve()
    if path == package or package in path.parents:
        raise ValueError('Plot output must be outside the controller package')
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_report(csv_path, output, window=1.0):
    import matplotlib.pyplot as plt
    data = read_tracking(csv_path)
    if data is None or len(data['elapsed']) < 2:
        raise ValueError('At least two logged samples are needed for an evaluation report')
    output = prepare_output(output)
    metadata = load_json(csv_path.with_suffix('.json'))
    status = load_json(csv_path.with_suffix('.status.json'))
    summary, signals, rolling, position, distance, ref_distance = measures(data, window)
    approach = read_approach(csv_path)
    if approach is not None:
        summary['approach_distance_m'] = float(cumulative_distance(approach['x'], approach['y'])[-1])
        summary['approach_logged_duration_s'] = float(approach['elapsed'][-1]-approach['elapsed'][0])
        summary['total_odometry_distance_m'] = float(cumulative_distance(
            np.r_[approach['x'], data['x']], np.r_[approach['y'], data['y']])[-1])
    summary.update(source_csv=str(csv_path.resolve()), controller_status=status)
    t = data['elapsed']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(output / 'evaluation.pdf') as pdf:
        def finish(fig, filename):
            for ax in fig.axes:
                ax.grid(True, alpha=0.25)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(output / filename, dpi=170)
            pdf.savefig(fig)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.5, 7))
        rx, ry = full_reference(data, metadata)
        ax.plot(rx, ry, '--', color='black', label='Planned trajectory')
        ax.plot(data['x'], data['y'], color='tab:blue', lw=1.4, label='Robot odometry estimate')
        if approach is not None:
            ax.plot(approach['x'], approach['y'], color='tab:orange', label='Initial pose → reference start')
            ax.scatter(approach['x'][0], approach['y'][0], c='purple', marker='s', label='Placed initial pose', zorder=5)
        ax.scatter(data['x'][0], data['y'][0], c='green', marker='o', label='Logged start', zorder=4)
        ax.scatter(data['x'][-1], data['y'][-1], c='red', marker='x', label='Logged end', zorder=5)
        ax.set(xlabel='x [m], odom frame', ylabel='y [m], odom frame',
               title=f"Trajectory overlay — paper Fig. 8\nOdometry travel: {distance[-1]:.3f} m | position RMSE: {summary['position_rmse_m']:.4f} m")
        ax.set_aspect('equal', adjustable='datalim')
        finish(fig, '01_trajectory_overlay.png')

        fig, ax = plt.subplots(figsize=(10, 3.5))
        # Continuous desired angle; estimate shown on its nearest error branch.
        desired = np.unwrap(data['theta_d'])
        ax.plot(t, desired, '--', c='black', label='Desired heading')
        ax.plot(t, desired - signals['etheta'], label='Odometry heading')
        ax.set(xlabel='Elapsed time [s]', ylabel='Heading [rad]', title='Orientation — paper Fig. 7')
        finish(fig, '02_heading.png')

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(t, position, label='Position error norm [m]')
        axes[0].set(ylabel='Position error [m]', title='Tracking errors — paper Fig. 9')
        axes[1].plot(t, signals['ex'], label='x error [m]')
        axes[1].plot(t, signals['ey'], label='y error [m]')
        axes[1].set(xlabel='Elapsed time [s]', ylabel='Coordinate errors [m]')
        finish(fig, '03_tracking_errors.png')

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(t, np.sqrt(position ** 2 + signals['etheta'] ** 2), label='sqrt(ex² + ey² + eθ²)')
        ax.set(xlabel='Elapsed time [s]', ylabel='Combined norm (mixed m and rad)',
               title='Full tracking-vector norm — paper Fig. 9 convention; not a distance')
        finish(fig, '04_tracking_vector_norm.png')

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        for ax, ref, cmd, measured, unit in zip(axes, ('v_ref', 'omega_ref'), ('v_cmd', 'omega_cmd'),
                                               ('v_measured', 'omega_measured'), ('m/s', 'rad/s')):
            for key, label, style in ((ref, 'Reference', '--'), (cmd, 'Published STA', '-'),
                                      (measured, 'Odometry velocity', ':')):
                ax.plot(t, data[key], style, lw=1, label=label)
            ax.set_ylabel(f'Velocity [{unit}]')
        axes[0].set_title('Applied control signals — paper Fig. 10')
        axes[-1].set_xlabel('Elapsed time [s]')
        finish(fig, '05_control_signals.png')

        for keys, units, filename, title in (
            (('ex', 'ey', 'etheta'), ('m', 'm', 'rad'), '06_error_moving_rms.png', 'Error RMS — paper Fig. 11'),
            (('v', 'omega'), ('m/s', 'rad/s'), '07_control_moving_rms.png', 'Published control RMS — paper Fig. 12')):
            fig, axes = plt.subplots(len(keys), 1, figsize=(10, 2.4 * len(keys)), sharex=True)
            for ax, key, unit in zip(axes, keys, units):
                times, values = rolling[key]
                ax.plot(times, values, label=f'{key} moving RMS')
                if not len(values):
                    ax.text(0.5, 0.5, 'Run shorter than one full RMS window', transform=ax.transAxes, ha='center')
                ax.set_ylabel(f'RMS [{unit}]')
            axes[0].set_title(f'{title} ({window:g} s trailing window)')
            axes[-1].set_xlabel('Elapsed time [s]')
            finish(fig, filename)

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(t, distance, label='Odometry-estimated travel')
        axes[0].plot(t, ref_distance, '--', label='Reference travel over logged interval')
        axes[0].set(ylabel='Cumulative path length [m]', title='How far the robot travelled (odometry estimate)')
        axes[1].plot(t, signals['etheta'], label='Wrapped heading error')
        axes[1].set(xlabel='Elapsed time [s]', ylabel='Heading error [rad]')
        finish(fig, '08_distance_and_heading_error.png')

    (output / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    with (output / 'moving_rms.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['elapsed', 'ex_rms_m', 'ey_rms_m', 'etheta_rms_rad', 'v_rms_m_s', 'omega_rms_rad_s'])
        times = rolling['ex'][0]
        writer.writerows(zip(times, *(rolling[key][1] for key in signals)))
    units = dict(ex='m', ey='m', etheta='rad', v='m/s', omega='rad/s')
    with (output / 'performance_table.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['index', 'unit', 'minimum', 'maximum', 'time_weighted_mean'])
        for key, stats in summary['moving_rms_statistics'].items():
            writer.writerow([key, units[key], *(stats.values() if stats else ('', '', ''))])
    (output / 'README.md').write_text(
        f"# Recorded STA evaluation\n\nSource: `{csv_path.name}`\n\n"
        f"Odometry-estimated travel: **{distance[-1]:.3f} m**. "
        f"Position RMSE against the planned reference: **{summary['position_rmse_m']:.4f} m**.\n\n"
        f"No independent ground truth was supplied. Wheel slip and odometry drift cannot be assessed from these logs alone. "
        f"Distances cover the logged control interval only; they include odometry estimation noise.\n\n"
        f"[Paper]({PAPER}): plots correspond to Figs. 7–12; the performance table follows Tables 7–11. "
        f"Only this recorded STA run is shown. No comparison-controller or paper measurements were fabricated. "
        f"RMS uses full {window:g} s trailing windows with time weighting and no zero padding. "
        f"Control RMS uses published limited commands, not the unbounded internal STA output.\n\n"
        f"`evaluation.pdf` contains all eight figures. `metrics.json`, `moving_rms.csv` and "
        f"`performance_table.csv` contain numerical results. Check `controller_status` in the metrics "
        f"to distinguish completed, interrupted and faulted runs.\n")
    return summary


def latest_csv(directory):
    files = list(directory.glob('sta_*.csv'))
    return max(files, key=lambda p: (p.stat().st_mtime_ns, p.name)) if files else None


def observe(args):
    import matplotlib.pyplot as plt
    output = prepare_output(args.output or WORKSPACE / 'plots')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if not args.headless:
        plt.ion()
        plt.show(block=False)
    print('Watching CSV logs only. This observer cannot command the robot. Ctrl+C closes it.', flush=True)
    print(f'Live snapshots and completed-run reports: {output}', flush=True)
    last_signature = None
    completed = set()
    try:
        while args.headless or plt.fignum_exists(fig.number):
            source = args.csv or latest_csv(args.results_directory)
            if source and source.exists():
                approach_csv = approach_path(source)
                signature = (source, source.stat().st_size, source.with_suffix('.status.json').exists(),
                             approach_csv.stat().st_size if approach_csv.exists() else 0)
                if signature != last_signature:
                    data = read_tracking(source, live=True)
                    approach = read_approach(source, live=True)
                    if data is not None or approach is not None:
                        run_output = prepare_output(output / source.stem)
                        if approach is not None and data is not None:
                            observed_x = np.r_[approach['x'], data['x']]
                            observed_y = np.r_[approach['y'], data['y']]
                            offset = approach['sim_time'][0] - approach['elapsed'][0]
                            t = np.r_[approach['elapsed'], data['sim_time']-offset]
                        else:
                            observed = data if data is not None else approach
                            observed_x, observed_y, t = observed['x'], observed['y'], observed['elapsed']
                        distance = cumulative_distance(observed_x, observed_y)
                        rx, ry = full_reference(data, load_json(source.with_suffix('.json')))
                        for ax in axes:
                            ax.clear()
                            ax.grid(True, alpha=0.25)
                        axes[0].plot(rx, ry, '--', c='black', label='Planned trajectory')
                        if approach is not None:
                            axes[0].plot(approach['x'], approach['y'], c='tab:orange', label='Approach to reference start')
                        if data is not None:
                            axes[0].plot(data['x'], data['y'], label='Tracking odometry estimate')
                        axes[0].scatter(observed_x[0], observed_y[0], c='green', label='Initial pose', zorder=4)
                        axes[0].scatter(observed_x[-1], observed_y[-1], c='red', label='Latest pose', zorder=5)
                        axes[0].set(xlabel='x [m]', ylabel='y [m]', title='Live trajectory — odom frame')
                        axes[0].set_aspect('equal', adjustable='datalim')
                        axes[1].plot(t, distance, label='Odometry-estimated travel')
                        axes[1].set(xlabel='Elapsed time [s]', ylabel='Distance [m]', title=f'Travelled: {distance[-1]:.3f} m')
                        for ax in axes:
                            ax.legend(fontsize=8)
                        status = load_json(source.with_suffix('.status.json'))
                        state = ('faulted' if status.get('fault') else 'completed' if status.get('completed')
                                 else 'interrupted' if status.get('interrupted')
                                 else 'acquiring reference start' if data is None else 'tracking')
                        fig.suptitle(f'{source.name} | {state} | no independent ground truth')
                        fig.tight_layout()
                        fig.savefig(run_output / 'live.png', dpi=120)
                        if status and data is not None and len(data['elapsed']) >= 2 and signature not in completed:
                            save_report(source, run_output, args.window)
                            completed.add(signature)
                            print(f'Report saved: {run_output}', flush=True)
                    last_signature = signature
            if args.headless:
                time.sleep(args.refresh)
            else:
                plt.pause(args.refresh)
    except KeyboardInterrupt:
        pass
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path, help='CSV file; omit to select the newest sta_*.csv')
    parser.add_argument('--results-directory', type=Path, default=WORKSPACE / 'hardware_results')
    parser.add_argument('--output', type=Path, help='Separate plots directory (never the controller package)')
    parser.add_argument('--live', action='store_true', help='Watch a CSV or follow the newest run; stop with Ctrl+C')
    parser.add_argument('--headless', action='store_true', help='Save live.png without a desktop window')
    parser.add_argument('--refresh', type=float, default=1.0, help='Live refresh period in seconds')
    parser.add_argument('--window', type=float, default=1.0, help='Trailing RMS window in seconds; paper uses 1')
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.refresh, args.window)):
        parser.error('refresh and window must be positive finite numbers')
    import matplotlib
    matplotlib.use('Agg' if not args.live or args.headless else 'TkAgg')
    try:
        if args.live:
            observe(args)
        else:
            source = args.csv or latest_csv(args.results_directory)
            if source is None:
                parser.error('No tracking CSV found; run the controller first or specify a CSV')
            output = args.output or WORKSPACE / 'plots' / source.stem
            summary = save_report(source, output, args.window)
            print(f"Odometry-estimated travel: {summary['odometry_distance_m']:.3f} m")
            print(f"Position RMSE: {summary['position_rmse_m']:.4f} m")
            print(f'Report: {Path(output).resolve()}')
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
