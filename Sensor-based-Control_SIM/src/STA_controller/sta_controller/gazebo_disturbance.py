"""Isolated Gazebo wrench trial with continuous STA or moving path capture.

Ground truth provides independent visualization and offline evaluation while
the wrench remains present. It is never injected into controller feedback.
"""
import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
import yaml

from .experiments import (PACKAGE_SOURCE, WORKSPACE, align_truth, dump,
                          isolated_environment, prepare_run, read_csv, stop_process)
from .simulation_model import read_config, scenario
from .trajectory import FigureEight


def resolve_assets(override=None):
    from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
    if override:
        return Path(override).expanduser().resolve()
    try:
        return Path(get_package_share_directory('turtlebot3_gazebo'))
    except PackageNotFoundError:
        # Use only assets from the other workspace, never its ROS/controller overlay.
        candidates = (
            Path.home()/'turtlebot3_ws/install/turtlebot3_gazebo/share/turtlebot3_gazebo',
            Path.home()/'turtlebot3_ws/src/turtlebot3_simulations/turtlebot3_gazebo')
        for path in candidates:
            if (path/'models/turtlebot3_burger/model.sdf').is_file():
                return path.resolve()
    raise FileNotFoundError('Supply --assets-directory pointing to turtlebot3_gazebo (models/ and worlds/)')


def make_trial(settings, baseline=False, assets_directory=None):
    if 'blower_model' in settings:
        from .makita_blower import target_force_settings
        settings = target_force_settings(settings)
    config = read_config(PACKAGE_SOURCE)
    config['simulation'].update(settings['simulation'])
    config['simulation']['assets_directory'] = str(resolve_assets(assets_directory))
    disturbance = deepcopy(settings['disturbance'])
    if any(len(disturbance[key]) != 3 for key in ('direction', 'torque', 'offset_from_com')):
        raise ValueError('Disturbance direction, torque and COM offset require three components')
    values = (disturbance['start'], disturbance['duration'], disturbance['force'],
              *disturbance['direction'], *disturbance['torque'], *disturbance['offset_from_com'])
    if (not all(math.isfinite(v) for v in values) or disturbance['start'] < 0 or
            disturbance['duration'] <= 0 or disturbance['force'] < 0):
        raise ValueError('Disturbance needs finite components, nonnegative start/force and positive duration')
    if disturbance.get('direction_frame', 'world') not in ('world', 'body'):
        raise ValueError('Direction frame must be world or body')
    if math.sqrt(sum(v*v for v in disturbance['direction'])) < 1e-12:
        raise ValueError('Disturbance direction cannot be zero')
    boost_duration = disturbance.get('boost_duration', 0.)
    boost = disturbance.get('boost_torque', [0., 0., 0.])
    if (not math.isfinite(boost_duration) or not 0 <= boost_duration <= disturbance['duration'] or
            len(boost) != 3 or not all(math.isfinite(v) for v in boost)):
        raise ValueError('Torque boost needs three finite components and duration within the disturbance window')
    for key in ('position_tolerance', 'heading_tolerance', 'confirmation_seconds'):
        if not math.isfinite(settings['evaluation'][key]) or settings['evaluation'][key] <= 0:
            raise ValueError(f'evaluation.{key} must be finite and positive')
    departure = settings['evaluation'].get('departure_position_threshold', settings['evaluation']['position_tolerance'])
    if not math.isfinite(departure) or departure < settings['evaluation']['position_tolerance']:
        raise ValueError('Departure position threshold must be finite and at least the recovery tolerance')
    params = yaml.safe_load((PACKAGE_SOURCE/'config/controller_hardware.yaml').read_text())['sta_controller']['ros__parameters']
    mode = settings.get('controller_mode', 'moving_capture')
    if mode not in ('sta', 'moving_capture'):
        raise ValueError('controller_mode must be sta or moving_capture')
    params.update(use_sim_time=True, disturbance_recovery=True, hold_on_pose_deviation=False,
                  rejoin_on_pose_deviation=(mode == 'moving_capture'), recovery_wait_time=0., timed_disturbance=False,
                  resume_after_odom_gap=False, auto_export_results=False, check_robot_connection=True)
    # Legacy force windows retain their original reference period. The default
    # hardware-match profile inherits the current physical speed instead.
    params['trajectory_frequency'] = settings.get('trajectory_frequency', params['trajectory_frequency'])
    feedback=deepcopy(settings.get('pose_feedback',{'mode':'wheel_imu'}))
    if feedback['mode'] != 'wheel_imu':
        raise ValueError('Pose feedback must be native wheel_imu')
    trajectory = FigureEight(params['trajectory_amplitude_x'], params['trajectory_amplitude_y'],
                            params['trajectory_frequency'])
    if disturbance['start']>=trajectory.period:
        raise ValueError('Start the disturbance during trajectory tracking')
    if (not disturbance.get('continuous_until_finish',False) and
            disturbance['start']+disturbance['duration'] >= trajectory.period):
        raise ValueError('End the wrench before final alignment; recovery must be evaluated during tracking')
    disturbance.update(enabled=not baseline, activation_mode='time_window', distance_exponent=0.)
    physical = deepcopy(settings.get('physical', {}))
    physical.update(odometry_mode='wheel_imu', imu_enabled=True, blower=disturbance)
    definition = scenario(config, 'forward_baseline' if baseline else 'forward_sustained_wrench', 1100, physical)
    definition.update(duration=trajectory.period, controller_overrides=params,
                      gains={key: params[key] for key in ('k11', 'k12', 'k21', 'k22')},
                      trajectory=dict(amplitude_x=trajectory.a, amplitude_y=trajectory.b, frequency=trajectory.w),
                      experiment='continuous_forward_recovery', evaluation=settings['evaluation'],
                      pose_feedback=feedback,
                      recovery_controller=('Continuous STA tracking; no path-capture switch' if mode == 'sta' else
                                           'STA tracking with moving_path_capture, matching the physical run'))
    if 'blower_model' in settings:
        definition['blower_model'] = deepcopy(settings['blower_model'])
        hold = config['simulation'].get('wrench_hold_seconds', .15)
        if not math.isfinite(hold) or not .05 <= hold <= 1.:
            raise ValueError('Wrench hold must be within [0.05, 1] seconds')
        definition['wrench_hold_seconds'] = hold
    return config, definition


def inspect_guarded_failure(process, directory, env, started, failure):
    """End a failed trial, freeze Gazebo and retain only visualization publishers."""
    guard = json.loads((directory/'safety_abort.json').read_text())
    epoch = json.loads((directory/'reference_epoch.json').read_text())['sim_time'] if (directory/'reference_epoch.json').exists() else None
    elapsed = None if epoch is None else guard['sim_time']-epoch
    detail = (f'roll={math.degrees(guard["roll"]):.1f} deg, pitch={math.degrees(guard["pitch"]):.1f} deg; '
              f'world position=({guard["x"]:.2f}, {guard["y"]:.2f}) m')
    print(f'TRIAL FAILED: simulation guard triggered; {detail}', flush=True)
    if elapsed is not None:
        print(f'Guard at tracking {elapsed:.3f} s. This is a failed load case, not recovery.', flush=True)
    # Stop controller/actuator/force updates immediately; do not wait for the
    # Gazebo transport CLI startup before ending the experiment.
    dump(directory/'inspection_request.json', dict(reason=failure, guard=guard))
    try:
        paused = subprocess.run(['gz', 'world', '-p', '1'], env=env, capture_output=True,
                                text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as error:
        dump(directory/'inspection.json', dict(state='pause_failed', error=str(error)))
        return False
    if paused.returncode:
        dump(directory/'inspection.json', dict(state='pause_failed', error=paused.stderr))
        return False
    deadline = time.monotonic()+5.
    while process.poll() is None and time.monotonic() < deadline:
        if (directory/'inspection_ready.json').exists() and list(directory.glob('sta_*.status.json')):
            break
        time.sleep(.05)
    else:
        dump(directory/'inspection.json', dict(state='shutdown_acknowledgment_failed'))
        return False
    dump(directory/'execution.json', dict(wall_seconds=time.monotonic()-started,
         launch_returncode=None, runner_failure=failure, inspection_active=True))
    metrics = evaluate_trial(directory)
    dump(directory/'inspection.json', dict(state='active', physics_pause_requested=True,
         tracking_seconds_at_guard=elapsed, result_passed=metrics['passed'], guard=guard))
    print('Gazebo is PAUSED FOR INSPECTION after the failed trial. Motors stopped; external force cleared.\n'
          f'Plots and metrics: {directory}\nClose the Gazebo window or press Ctrl+C to finish. '
          'The experiment will not resume.', flush=True)
    try:
        while process.poll() is None:
            time.sleep(.1)
    except KeyboardInterrupt:
        pass
    dump(directory/'inspection.json', dict(state='finished', physics_pause_requested=True,
         tracking_seconds_at_guard=elapsed, result_passed=metrics['passed'], guard=guard))
    return True


def execute_trial(definition, directory, config, gui=False, inspect_on_failure=True):
    env = isolated_environment(config)
    port = config['simulation']['gazebo_port']
    with socket.socket() as connection:
        connection.settimeout(.2)
        if connection.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError(f'Gazebo port {port} is occupied; select another port or stop that simulation')
    metadata = prepare_run(definition, directory, config)
    if 'blower_model' in metadata:
        from .mesh_jet import audit_model, prepare_jet
        if metadata['physical']['blower'].get('load_model') == 'mesh_jet':
            print('Preparing CAD / air-jet load model (cached after first use)...', flush=True)
            metadata = prepare_jet(metadata, directory, config['simulation']['assets_directory'],
                                   WORKSPACE/'results/_mesh_jet_cache')
            print('Estimated target-force range over body headings: '+str(
                metadata['blower_model']['jet_model']['force_range_over_body_azimuth_n'])+' N (uncalibrated)', flush=True)
            dump(directory/'scenario.json', metadata)
        else:
            dump(directory/'model_audit.json', audit_model(directory/'model.sdf'))
    command = ['ros2', 'launch', 'sta_controller', 'sta_phase2.launch.py',
               'run_directory:='+str(directory), 'gui:='+str(gui).lower()]
    dump(directory/'command.json', dict(argv=command, environment={
        key: env[key] for key in ('ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY', 'GAZEBO_MASTER_URI')}))
    started = time.monotonic()
    failure = ''
    inspected = False
    print(f'Gazebo run: {directory}', flush=True)
    load_summary=deepcopy(metadata['physical']['blower'])
    if load_summary.get('load_model')=='mesh_jet':load_summary['jet'].pop('table',None)
    print(f'Isolated ROS domain {env["ROS_DOMAIN_ID"]}; external wrench: {load_summary}', flush=True)
    with (directory/'launch.log').open('x') as log:
        process = subprocess.Popen(command, cwd=WORKSPACE, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if list(directory.glob('sta_*.status.json')):
                    time.sleep(.5)  # Retain independent truth after the final zero command.
                    if gui:
                        dump(directory/'inspection_request.json', {'reason':'experiment_finished'})
                        deadline=time.monotonic()+5.
                        while process.poll() is None and time.monotonic()<deadline:
                            if (directory/'inspection_ready.json').exists():break
                            if (directory/'inspection_failed.json').exists():break
                            time.sleep(.05)
                        if not (directory/'inspection_ready.json').exists():
                            failure='Could not acknowledge safe viewer retention'
                            break
                        dump(directory/'execution.json',dict(wall_seconds=time.monotonic()-started,
                            launch_returncode=None,runner_failure='',viewer_retained=True))
                        evaluate_trial(directory)
                        print('Experiment ended; motors stopped and force cleared. Results saved. Gazebo/RViz remain open; close Gazebo or press Ctrl+C to finish.',flush=True)
                        try:
                            while process.poll() is None:time.sleep(.1)
                        except KeyboardInterrupt:
                            pass
                    break
                for name in ('safety_abort.json', 'interface_fault.json'):
                    if (directory/name).exists():
                        failure = name
                if failure:
                    if gui and inspect_on_failure and failure == 'safety_abort.json':
                        inspected = inspect_guarded_failure(process, directory, env, started, failure)
                    break
                if time.monotonic()-started > max(180., definition['duration']*3+90):
                    failure = 'wall-time timeout'
                    break
                time.sleep(.1)
        except BaseException:
            failure = failure or 'execution interrupted'
            raise
        finally:
            stop_process(process)
            dump(directory/'execution.json', dict(wall_seconds=time.monotonic()-started,
                 launch_returncode=process.returncode, runner_failure=failure,
                 failed_trial_inspected=inspected))
    with socket.socket() as connection:
        connection.settimeout(.2)
        if connection.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError('Gazebo did not shut down; refusing to start another trial')
    return metadata


def covered_by_wrench(first, last, intervals, tolerance=.002):
    """Require accepted wrench intervals to cover the whole confirmation interval."""
    cursor = first
    for start, end in sorted(intervals):
        if end < cursor:
            continue
        if start > cursor+tolerance:
            return False
        cursor = max(cursor, end)
        if cursor >= last:
            return True
    return False


def recovery_during_force(t, position, heading, forward_command, forward_motion,
                          settings, intervals):
    band = ((position <= settings['position_tolerance']) &
            (np.abs(heading) <= settings['heading_tolerance']))
    disturbed_at, entered_at = None, None
    peak_position = peak_heading = 0.
    for i, stamp in enumerate(t):
        active = covered_by_wrench(stamp, stamp, intervals)
        if disturbed_at is None:
            excursion = (position[i] > settings.get('departure_position_threshold', settings['position_tolerance']) if
                         settings.get('require_position_excursion', False) else not band[i])
            if active and excursion:
                disturbed_at = i
            else:
                continue
        peak_position = max(peak_position, float(position[i]))
        peak_heading = max(peak_heading, float(abs(heading[i])))
        if not active:
            entered_at = None
            continue
        if not band[i]:
            entered_at = None
            continue
        if entered_at is None:
            entered_at = i
        if stamp-t[entered_at] >= settings['confirmation_seconds']:
            if not covered_by_wrench(t[entered_at], stamp, intervals):
                entered_at = None
                continue
            motion = slice(disturbed_at, i+1)
            return dict(detected=True, recovered_while_force_active=True,
                        departure_seconds=float(t[disturbed_at]),
                        confirmed_seconds=float(stamp), recovery_seconds=float(stamp-t[disturbed_at]),
                        peak_true_path_error_m=peak_position, peak_true_heading_error_rad=peak_heading,
                        final_true_path_error_m=float(position[i]),
                        minimum_forward_command_mps=float(np.min(forward_command[motion])),
                        minimum_true_forward_velocity_mps=float(np.min(forward_motion[motion])),
                        continuous_forward_motion=bool(np.all(forward_command[motion] > 0.) and
                                                       np.all(forward_motion[motion] > 0.)))
    return dict(detected=disturbed_at is not None, recovered_while_force_active=False,
                continuous_forward_motion=False, peak_true_path_error_m=peak_position,
                peak_true_heading_error_rad=peak_heading)


def evaluate_trial(directory):
    metadata = json.loads((directory/'scenario.json').read_text())
    if metadata.get('pose_feedback', {}).get('mode', 'wheel_imu') != 'wheel_imu':
        raise ValueError('This evaluator supports native wheel/IMU feedback only')
    execution = json.loads((directory/'execution.json').read_text())
    files = list(directory.glob('sta_*.csv'))
    if len(files) != 1 or not files[0].with_suffix('.status.json').exists():
        result = dict(passed=False, reason='No completed controller log/status', execution=execution)
        dump(directory/'recovery_metrics.json', result)
        return result
    source = files[0]
    status = json.loads(source.with_suffix('.status.json').read_text())
    data = read_csv(source)
    truth = read_csv(directory/'ground_truth.csv')
    if data is None or truth is None or not (directory/'encoder_origin.json').exists():
        result = dict(passed=False, reason='Missing controller, truth or odometry-origin samples', controller_status=status)
        dump(directory/'recovery_metrics.json', result)
        return result
    origin = json.loads((directory/'encoder_origin.json').read_text())['sim_time']
    x, y, theta, transform = align_truth(truth, origin, data['sim_time'])
    p = metadata['controller_parameters']
    trajectory = FigureEight(p['trajectory_amplitude_x'], p['trajectory_amplitude_y'], p['trajectory_frequency'])
    trajectory.align(p['start_x'], p['start_y'], p['start_yaw'])
    projected = [trajectory.sample(trajectory.project_near(
        float(px), float(py), min(trajectory.period, max(0., float(phase))), trajectory.period))
        for px, py, phase in zip(x, y, data['reference_elapsed'])]
    px, py, tangent = (np.array([getattr(ref, key) for ref in projected]) for key in ('x', 'y', 'theta'))
    position = np.hypot(x-px, y-py)
    heading = np.arctan2(np.sin(theta-tangent), np.cos(theta-tangent))
    vx, vy = (np.interp(data['sim_time'], truth['sim_time'], truth[key]) for key in ('vx_world', 'vy_world'))
    # Forward progress along the local reference tangent, using independent truth velocities.
    forward_motion = vx*np.cos(tangent+transform[2])+vy*np.sin(tangent+transform[2])
    force = read_csv(directory/'blower.csv')
    epoch = json.loads((directory/'reference_epoch.json').read_text())['sim_time']
    intervals = [] if force is None else [(float(row['start_time']-epoch),
        float(row['start_time']+row['duration']-epoch)) for row in force if row['accepted'] > 0]
    result = recovery_during_force(data['elapsed'], position, heading, data['v_cmd'],
                                   forward_motion, metadata['evaluation'], intervals)
    blower = metadata['physical']['blower']
    continuous=blower.get('continuous_until_finish',False)
    force_end=float(data['elapsed'][-1]) if continuous else blower['start']+blower['duration']
    active = (data['elapsed'] >= blower['start']) & (data['elapsed'] < force_end)
    if continuous:
        # End-point settling is allowed after completing the curve. The
        # external force stays on through that settling and is cleared only
        # when the experiment ends, independently of any recovery event.
        braking_phase=max(0.,trajectory.period-p['trajectory_ramp_time'])
        active &= data['reference_elapsed'] < braking_phase-1e-6
        result['forward_motion_assessment_end_phase']=braking_phase
        result['planned_endpoint_braking_excluded_from_motion_test']=True
    motion_end=float(data['elapsed'][active][-1]) if continuous and np.any(active) else force_end
    tail = active & (data['elapsed'] >= motion_end-2.)
    result['disturbance_window_end_seconds']=force_end
    endpoint=trajectory.sample(trajectory.period)
    result['true_endpoint_error_m']=float(math.hypot(x[-1]-endpoint.x,y[-1]-endpoint.y))
    result['true_endpoint_heading_error_rad']=float(abs(math.atan2(math.sin(theta[-1]-endpoint.theta),math.cos(theta[-1]-endpoint.theta))))
    body_forward=vx*np.cos(theta+transform[2])+vy*np.sin(theta+transform[2])
    commanded=active & (data['v_cmd']>.03)
    result['mean_commanded_forward_during_load_mps']=float(np.mean(data['v_cmd'][active])) if np.any(active) else None
    result['mean_actual_body_forward_during_load_mps']=float(np.mean(body_forward[active])) if np.any(active) else None
    result['actual_stall_fraction_when_commanded_forward']=float(np.mean(np.abs(body_forward[commanded])<.01)) if np.any(commanded) else None
    result.update(maximum_true_path_error_during_window_m=float(np.max(position[active])) if np.any(active) else None,
                  maximum_true_heading_error_during_window_rad=float(np.max(np.abs(heading[active]))) if np.any(active) else None,
                  minimum_true_forward_velocity_during_window_mps=float(np.min(forward_motion[active])) if np.any(active) else None,
                  last_two_seconds_true_path_error_max_m=float(np.max(position[tail])) if np.any(tail) else None,
                  last_two_seconds_true_heading_error_max_rad=float(np.max(np.abs(heading[tail]))) if np.any(tail) else None)
    result['tracking_at_end_of_force'] = bool(np.any(tail) and
        np.all(position[tail] <= metadata['evaluation']['position_tolerance']) and
        np.all(np.abs(heading[tail]) <= metadata['evaluation']['heading_tolerance']) and
        np.all(data['v_cmd'][tail] > 0.) and np.all(forward_motion[tail] > 0.))
    result['forward_motion_throughout_force'] = bool(np.any(active) and
        np.all(data['v_cmd'][active] > 0.) and np.all(forward_motion[active] > 0.))
    result['sta_tracking_only_during_force'] = bool(np.any(active) and np.all(data['path_rejoining'][active] == 0))
    result['wrench_verified_at_end_of_window'] = bool(np.any(tail) and covered_by_wrench(
        float(data['elapsed'][tail][0]), float(data['elapsed'][tail][-1]), intervals))
    result['first_accepted_force_seconds'] = min((start for start, end in intervals), default=None)
    result['full_window_force_coverage'] = bool(intervals and covered_by_wrench(
        max(blower['start'], result['first_accepted_force_seconds']),
        force_end, intervals))
    result['tracking_maintained_during_force'] = bool(np.any(active) and
        np.all(position[active] <= metadata['evaluation']['position_tolerance']) and
        np.all(np.abs(heading[active]) <= metadata['evaluation']['heading_tolerance']))
    result['maximum_localization_error_during_window_m'] = float(np.max(
        np.hypot(data['x'][active]-x[active], data['y'][active]-y[active]))) if np.any(active) else None
    result['maximum_estimated_target_error_during_window_m'] = float(np.max(
        np.hypot(data['xd'][active]-data['x'][active], data['yd'][active]-data['y'][active]))) if np.any(active) else None
    disturbance_summary=deepcopy(metadata['physical']['blower'])
    if disturbance_summary.get('load_model')=='mesh_jet':disturbance_summary['jet'].pop('table',None)
    accepted_force=[] if force is None else [math.sqrt(sum(float(row[key])**2 for key in
        ('fx_world','fy_world','fz_world'))) for row in force if row['accepted']>0
        and all(key in force.dtype.names for key in ('fx_world','fy_world','fz_world'))]
    result['accepted_target_force_range_n']=[min(accepted_force),max(accepted_force)] if accepted_force else [0.,0.]
    result.update(controller_completed=status['completed'], controller_fault=status['fault'],
                  pose_feedback=metadata.get('pose_feedback',{'mode':'wheel_imu'}),
                  deliberate_wait_samples=int(np.sum(data['recovery_waiting'] > 0)),
                  controller_mode=metadata['recovery_controller'],
                  measurement_source='Independent Gazebo truth aligned offline at encoder zero',
                  accepted_wrench_requests=len(intervals),
                  observed_recovery_events=status.get('tracking_error_events', []),
                  evaluation=metadata['evaluation'], disturbance=disturbance_summary,
                  completed_path_phase=status.get('completed_path_phase'),
                  full_path_phase=trajectory.period, execution=execution)
    if 'blower_model' in metadata:
        result['blower_model'] = deepcopy(metadata['blower_model'])
        jet_details=result['blower_model'].pop('jet_model',None)
        if jet_details:
            result['blower_model']['jet_model_summary']={key:jet_details[key] for key in
                ('method','force_range_over_body_azimuth_n','parameters','assumptions')}
    for name in ('safety_abort.json', 'interface_fault.json'):
        if (directory/name).exists():
            result[name.removesuffix('.json')] = json.loads((directory/name).read_text())
    baseline = not metadata['physical']['blower']['enabled']
    result['baseline'] = baseline
    maintained = (not metadata['evaluation'].get('require_visible_deviation', True) and
                  result['tracking_maintained_during_force'])
    result['passed'] = bool(status['completed'] and not status['fault'] and not execution['runner_failure'] and
        result['deliberate_wait_samples'] == 0 and (baseline or
        ((maintained or (result['detected'] and result['recovered_while_force_active'] and result['continuous_forward_motion'])) and
         result['tracking_at_end_of_force'])))
    if not baseline:
        result['passed'] = bool(result['passed'] and result['forward_motion_throughout_force'] and
                                result['wrench_verified_at_end_of_window'])
        if 'blower_model' in metadata:
            result['passed'] = bool(result['passed'] and result['full_window_force_coverage'])
        if continuous:
            result['passed']=bool(result['passed'] and result['true_endpoint_error_m']<=metadata['evaluation']['position_tolerance']
                                  and result['true_endpoint_heading_error_rad']<=metadata['evaluation']['heading_tolerance'])
    result['disturbance_outcome'] = ('baseline' if baseline else
        'tracking_maintained' if result['passed'] and maintained else
        'recovered_under_load' if result['passed'] else 'criteria_not_met')
    dump(directory/'recovery_metrics.json', result)
    report(directory, data, x, y, position, heading, forward_motion, trajectory, result)
    if metadata.get('slip_diagnostics'):
        from .slip_diagnostics import export_slip
        export_slip(directory)
    return result


def report(directory, data, x, y, position, heading, forward_motion, trajectory, metrics):
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/sta_gazebo_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = data['elapsed']
    has_push = metrics['disturbance']['force'] > 0
    fig, axes = plt.subplots(6 if has_push else 5, 1, figsize=(10, 14 if has_push else 12), sharex=True)
    axes[0].plot(t, 100*position, label='Ground-truth distance to original curve')
    axes[0].axhline(100*metrics['evaluation']['position_tolerance'], ls='--', color='black', label='Recovery tolerance')
    axes[0].set_ylabel('Path error [cm]')
    axes[1].plot(t, np.rad2deg(heading), label='Ground-truth heading error to curve')
    axes[1].set_ylabel('Heading error [degrees]')
    axes[2].plot(t, data['v_cmd'], label='Commanded forward speed')
    axes[2].plot(t, forward_motion, label='True speed along path tangent', alpha=.8)
    axes[2].set_ylabel('Speed [m/s]')
    axes[3].plot(t, data['reference_elapsed'], label='Reference path progress')
    axes[3].set_ylabel('Path phase [s]')
    blower = metrics['disturbance']
    wrench = read_csv(directory/'blower.csv')
    if wrench is not None:
        epoch = json.loads((directory/'reference_epoch.json').read_text())['sim_time']
        accepted = wrench[wrench['accepted'] > 0]
        if len(accepted):
            stamps, yaw_values, force_values = [t[0]], [0.], [0.]
            last_end = None
            for row in accepted:
                start = float(row['start_time']-epoch)
                if last_end is not None and start > last_end:
                    stamps.append(last_end); yaw_values.append(0.); force_values.append(0.)
                stamps.append(start); yaw_values.append(float(row['tz_world']))
                force_values.append(math.sqrt(sum(float(row[key])**2 for key in ('fx_world','fy_world','fz_world'))))
                last_end = float(row['start_time']+row['duration']-epoch)
            stamps.extend([last_end, max(t[-1], last_end)])
            yaw_values.extend([0.,0.]); force_values.extend([0.,0.])
            axes[4].step(stamps, yaw_values, where='post', label='Accepted external yaw torque')
            if has_push:
                axes[5].step(stamps, force_values, where='post', label='Accepted force magnitude')
    axes[4].set_ylabel('Yaw torque [N m]')
    if has_push:
        axes[5].set_ylabel('Force [N]')
    axes[-1].set_xlabel('Tracking time [s]')
    for ax in axes:
        if blower['enabled']:
            ax.axvspan(blower['start'], metrics.get('disturbance_window_end_seconds',blower['start']+blower['duration']), color='orange', alpha=.16, label='External wrench scheduled ON')
        if metrics.get('recovered_while_force_active'):
            ax.axvline(metrics['confirmed_seconds'], color='green', ls=':', label='True recovery confirmed while wrench ON')
        ax.grid(alpha=.2); ax.legend(fontsize=8, loc='best')
    axes[0].set_title('Continuous forward recovery: '+('PASS' if metrics['passed'] else 'criteria not met')+
                      '\n'+metrics['controller_mode']+'; independent truth evaluation')
    fig.tight_layout(); fig.savefig(directory/'recovery.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 7))
    curve = [trajectory.sample(float(phase)) for phase in np.linspace(0., trajectory.period, 1500)]
    ax.plot([r.x for r in curve], [r.y for r in curve], '--', color='black', label='Original reference curve')
    ax.plot(x, y, label='Gazebo ground truth')
    ax.plot(data['x'], data['y'], alpha=.65, label='Wheel + IMU odometry')
    active = (t >= blower['start']) & (t < metrics.get('disturbance_window_end_seconds',blower['start']+blower['duration']))
    if blower['enabled']:
        ax.plot(x[active], y[active], color='orange', lw=2, label='Actual path while wrench scheduled ON')
    ax.set(xlabel='x [m]', ylabel='y [m]', title='Fixed geometric path and forward recovery')
    ax.set_aspect('equal'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(directory/'trajectory.png', dpi=150); plt.close(fig)
    with (directory/'truth_recovery.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('elapsed', 'true_x', 'true_y', 'true_path_error', 'true_heading_error', 'true_forward_velocity'))
        writer.writerows(zip(t, x, y, position, heading, forward_motion))


def main(args=None):
    from .makita_blower import DIRECTIONS, APPLICATIONS, override_load_case
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PACKAGE_SOURCE/'config/gazebo_disturbance.yaml')
    parser.add_argument('--assets-directory', type=Path)
    parser.add_argument('--output-directory', type=Path)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--close-on-failure', action='store_true',
                        help='Close GUI immediately at a guard; default retains a paused inspection view')
    parser.add_argument('--force-n', type=float)
    parser.add_argument('--force-start', type=float)
    parser.add_argument('--force-duration', type=float)
    parser.add_argument('--controller-mode', choices=('sta','moving_capture'))
    parser.add_argument('--wheel-speed-threshold', type=float, default=.03)
    parser.add_argument('--true-speed-threshold', type=float, default=.01)
    parser.add_argument('--slip-min-duration', type=float, default=.5)
    parser.add_argument('--speed-deficit-threshold', type=float, default=.03)
    parser.add_argument('--force-fraction', type=float, help='Assumed fraction of Makita rated force, 0 to 1')
    parser.add_argument('--force-direction', choices=DIRECTIONS, help='Push direction; diagonals retain the same total force')
    parser.add_argument('--direction-frame', choices=('world', 'body'))
    parser.add_argument('--application', choices=APPLICATIONS, help='Assumed COM-relative force application point')
    parser.add_argument('--evaluate', type=Path, help='Re-evaluate an existing run without starting Gazebo')
    options = parser.parse_args(args)
    if options.evaluate is not None:
        result = evaluate_trial(options.evaluate.resolve())
        print(json.dumps(result, indent=2), flush=True)
        raise SystemExit(0 if result['passed'] else 1)
    settings = yaml.safe_load(options.config.read_text())
    settings = override_load_case(settings, options.force_fraction, options.force_direction,
                                  options.direction_frame, options.application, options.force_n,
                                  options.force_start, options.force_duration, options.controller_mode)
    config, definition = make_trial(settings, options.baseline, options.assets_directory)
    diagnostic=options.force_n is not None
    if diagnostic:
        thresholds=dict(wheel_speed_threshold=options.wheel_speed_threshold,
            true_speed_threshold=options.true_speed_threshold,min_duration=options.slip_min_duration,
            speed_deficit_threshold=options.speed_deficit_threshold)
        if any(not math.isfinite(v) or v<=0 for v in thresholds.values()):
            parser.error('Slip thresholds must be finite and positive')
        definition['slip_diagnostics']=thresholds
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    default_output=WORKSPACE/'results/blower_slip'/('experiment_'+stamp) if diagnostic else WORKSPACE/'results/continuous_gazebo'/stamp
    directory=(options.output_directory or default_output).resolve()
    try:
        execute_trial(definition, directory, config, options.gui, not options.close_on_failure)
        result = evaluate_trial(directory)
    except KeyboardInterrupt:
        raise SystemExit(130)
    print(json.dumps(result, indent=2), flush=True)
    print(f'Logs, ground-truth metrics and plots: {directory}', flush=True)
    print('EXPERIMENT RESULT: '+('PASSED' if result['passed'] else 'FAILED — recovery criteria not met'), flush=True)
    if not result['passed']:
        execution=result.get('execution', {})
        completed_trial=(result.get('controller_completed') and not result.get('controller_fault') and
                         not execution.get('runner_failure'))
        if options.gui and (execution.get('failed_trial_inspected') or completed_trial):
            print('Experiment viewer finished. The FAILED result is retained in recovery_metrics.json.', flush=True)
            return
        raise SystemExit(1)
