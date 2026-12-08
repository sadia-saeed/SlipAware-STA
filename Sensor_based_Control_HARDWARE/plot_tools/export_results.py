#!/usr/bin/env python3
"""Reliable post-run result export. Only the worker imports plotting libraries."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def paths(source, output=None, public_video=None):
    source = Path(source).resolve()
    root = source.parent.parent
    output = Path(output).resolve() if output else root/'plots'/source.stem/'complete_report'
    public = Path(public_video).resolve() if public_video else root/'videos'/(source.stem+'.mp4')
    return source, output, public


def fingerprint(source):
    status = source.with_suffix('.status.json')
    return dict(csv_bytes=source.stat().st_size, csv_modified_ns=source.stat().st_mtime_ns,
                status_modified_ns=status.stat().st_mtime_ns if status.exists() else None)


def export_is_complete(source, output, fps=None, speed=None):
    state = read_json(output/'export_status.json')
    if state.get('fingerprint') != fingerprint(source):
        return False
    if state.get('state') == 'skipped':
        return True
    if state.get('state') != 'complete':
        return False
    video = read_json(output/'video.json')
    if fps is not None and video.get('fps') != fps:
        return False
    if speed is not None and video.get('playback_speed') != speed:
        return False
    required = state.get('png_files', ['01_trajectory_all_events.png', 'all_errors_dashboard.png'])
    return ((output/'experiment_replay.mp4').is_file() and
            (output/'video.json').is_file() and (output/'metrics.json').is_file() and
            all((output/name).is_file() for name in required) and
            len(list(output.glob('*.png'))) >= max(1, state.get('png_count', 1)) and
            Path(state.get('public_video', '/nonexistent')).is_file())


def queue_export(source, output=None, public_video=None, fps=10., speed=1.):
    """Start an independent worker; safe to call after ROS has shut down."""
    source, output, public = paths(source, output, public_video)
    output.mkdir(parents=True, exist_ok=True)
    status_file = output/'export_status.json'
    if export_is_complete(source, output, fps, speed):
        return read_json(status_file)
    old = read_json(status_file)
    if old.get('state') in ('queued', 'running'):
        with (output/'.export.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return old
        if old.get('pid') is None and time.time()-old.get('queued_at_unix', 0) < 30:
            return old
    state = dict(state='queued', pid=None, source=str(source), output=str(output),
                 public_video=str(public), fingerprint=fingerprint(source), queued_at_unix=time.time())
    write_json(status_file, state)
    environment = os.environ.copy()
    environment.update(MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    try:
        with (output/'export.log').open('a') as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), str(source),
                 '--output', str(output), '--public-video', str(public),
                 '--fps', str(fps), '--speed', str(speed)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=environment, start_new_session=True)
        # The worker writes its PID itself, avoiding a race with completion.
        return dict(state, pid=process.pid)
    except Exception as error:
        state.update(state='failed', error=str(error))
        write_json(status_file, state)
        raise


def latest_link(link, target):
    """Update generated shortcuts without replacing a user's ordinary directory."""
    if link.exists() and not link.is_symlink():
        return f'Preserved existing ordinary path: {link}'
    temporary = link.with_name(link.name+f'.{os.getpid()}.tmp')
    temporary.symlink_to(os.path.relpath(target, link.parent))
    temporary.replace(link)
    return None


def publish_results(source, output, public):
    public.parent.mkdir(parents=True, exist_ok=True)
    temporary = public.with_name(public.name+f'.{os.getpid()}.tmp')
    shutil.copy2(output/'experiment_replay.mp4', temporary)
    temporary.replace(public)
    plots_root = output.parent.parent if output.name == 'complete_report' else output.parent
    with (plots_root/'.export_index.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        previous = read_json(plots_root/'latest_run.json')
        if source.stat().st_mtime_ns >= previous.get('source_modified_ns', 0):
            warnings = [latest_link(plots_root/'latest', output), latest_link(public.parent/'latest.mp4', public)]
            write_json(plots_root/'latest_run.json', dict(source=str(source), output=str(output),
                public_video=str(public), source_modified_ns=source.stat().st_mtime_ns,
                warnings=[w for w in warnings if w]))
    return public


def export_run(source, output=None, public_video=None, force=False, video_only=False, fps=10., speed=1.):
    source, output, public = paths(source, output, public_video)
    output.mkdir(parents=True, exist_ok=True)
    plots_root = output.parent.parent if output.name == 'complete_report' else output.parent
    status_file = output/'export_status.json'
    with (output/'.export.lock').open('a') as run_lock:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return read_json(status_file)
        if not force and export_is_complete(source, output, fps, speed):
            return read_json(status_file)
        state = dict(state='queued', pid=os.getpid(), source=str(source), output=str(output),
            public_video=str(public), fingerprint=fingerprint(source),
            started_at=datetime.now(timezone.utc).isoformat())
        write_json(status_file, state)
        # Serialize rendering and lower its priority. No renderer runs in the
        # control timer, and closing a live viewer cannot cancel this worker.
        with (plots_root/'.export_queue.lock').open('a') as queue_lock:
            fcntl.flock(queue_lock, fcntl.LOCK_EX)
            try:
                if not read_json(source.with_suffix('.status.json')):
                    state.update(state='waiting_for_run_close', reason='Final controller status has not been saved yet')
                    write_json(status_file, state)
                    print(state['reason'], flush=True)
                    return state
                with source.open() as handle:
                    samples = sum(1 for _ in csv.DictReader(handle))
                if samples < 2:
                    state.update(state='skipped', reason='Fewer than two tracking samples; no tracking video can be created', tracking_samples=samples)
                    write_json(status_file, state)
                    print(state['reason'], flush=True)
                    return state
                try:
                    os.nice(10)
                except OSError:
                    pass
                os.environ.update(MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
                os.environ.setdefault('MPLCONFIGDIR', '/tmp/sta_experiment_matplotlib')
                import matplotlib
                matplotlib.use('Agg')
                from experiment_report import Experiment, save_report, save_video
                state.update(state='running', step='plots' if not video_only else 'video')
                write_json(status_file, state)
                run = Experiment(source)
                if not video_only:
                    save_report(run, output)
                state['step'] = 'video'
                write_json(status_file, state)
                save_video(run, output, fps=fps, speed=speed)
                publish_results(source, output, public)
                png_files = sorted(p.name for p in output.glob('*.png'))
                state.update(state='complete', step='finished', png_count=len(png_files), png_files=png_files,
                    completed_at=datetime.now(timezone.utc).isoformat())
                write_json(status_file, state)
                print(f'RESULTS SAVED: {output}\nVIDEO: {public}', flush=True)
                return state
            except BaseException as error:
                state.update(state='failed', error=f'{type(error).__name__}: {error}')
                write_json(status_file, state)
                traceback.print_exc()
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--public-video', type=Path)
    parser.add_argument('--recover', action='store_true', help='Restore exports from closed recorded runs')
    parser.add_argument('--results-directory', type=Path, default=Path(__file__).resolve().parents[1]/'hardware_results')
    parser.add_argument('--last', type=int, default=6)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--fps', type=float, default=10.)
    parser.add_argument('--speed', type=float, default=1.)
    args = parser.parse_args()
    if args.last < 1 or any(not math.isfinite(v) or v <= 0 for v in (args.fps, args.speed)):
        parser.error('last, fps and speed must be positive finite values')
    if args.recover:
        candidates = [p.with_suffix('').with_suffix('.csv') for p in args.results_directory.glob('sta_*.status.json')]
        sources = sorted((p for p in candidates if p.exists()),
                         key=lambda p: p.stat().st_mtime_ns, reverse=True)[:args.last]
        for source in reversed(sources):
            print(f'Exporting {source.name}', flush=True)
            export_run(source, force=args.force, fps=args.fps, speed=args.speed)
    elif args.csv:
        export_run(args.csv, args.output, args.public_video, args.force, fps=args.fps, speed=args.speed)
    else:
        parser.error('Provide a CSV or --recover')


if __name__ == '__main__':
    main()
