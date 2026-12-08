"""Reproducible sequential Gazebo experiments, metrics and bounded gain search.

All tracking measurements come from saved ROS/Gazebo logs. No surrogate plant
is used for the gain search. This module does not change the mathematical STA.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import numpy as np
import yaml

from .simulation_model import (BASELINE_GAINS, GAIN_NAMES, read_config, scenario,
                               controlled_scenarios, randomized_scenario,
                               generate_model, generate_world)

PACKAGE_SOURCE = Path(__file__).resolve().parents[1]
if (PACKAGE_SOURCE/'config').is_dir():
    WORKSPACE = PACKAGE_SOURCE.parents[1]
else:
    # Normal (non-symlink) installs put resources in share, not site-packages.
    from ament_index_python.packages import get_package_share_directory
    PACKAGE_SOURCE = Path(get_package_share_directory('sta_controller'))
    WORKSPACE = Path.cwd()
RESULTS = WORKSPACE/'results/phase2'
DOMAIN_RUNS = RESULTS/'2B_domain_randomization/final'


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


def command_record(command, directory, environment=None):
    with (RESULTS/'executed_commands.jsonl').open('a') as file:
        file.write(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'cwd': str(directory),
                               'argv': command, 'environment': environment or {}})+'\n')


def isolated_environment(config):
    env = os.environ.copy()
    domain, port = config['simulation']['ros_domain'], config['simulation']['gazebo_port']
    if domain in (0, 30, 83) or not 1 <= domain <= 100:
        raise ValueError('Choose a dedicated Phase 2 simulation domain in 1..100, excluding 0/30/83')
    env.update(ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY='1', TURTLEBOT3_MODEL='burger',
               GAZEBO_MASTER_URI=f'http://127.0.0.1:{port}', GAZEBO_MODEL_DATABASE_URI='',
               ROS_LOG_DIR='/tmp/sta_phase2_ros_logs', MPLCONFIGDIR='/tmp/sta_phase2_matplotlib')
    models = str(gazebo_assets(config)/'models')
    env['GAZEBO_MODEL_PATH'] = models+':/usr/share/gazebo-11/models:'+env.get('GAZEBO_MODEL_PATH', '')
    env['GAZEBO_PLUGIN_PATH'] = '/opt/ros/humble/lib:'+env.get('GAZEBO_PLUGIN_PATH', '')
    return env


def gazebo_assets(config):
    """Resolve installed assets or an explicit read-only simulation checkout."""
    from ament_index_python.packages import get_package_share_directory
    override = config['simulation'].get('assets_directory')
    path = Path(override).expanduser() if override else Path(get_package_share_directory('turtlebot3_gazebo'))
    if not (path/'models/turtlebot3_burger/model.sdf').is_file() or not (path/'worlds/empty_world.world').is_file():
        raise ValueError(f'Missing TurtleBot3 Gazebo model/world assets in {path}')
    return path.resolve()


def prepare_run(definition, directory, config):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    metadata = deepcopy(definition)
    metadata.update(simulation_only=True, output_directory=str(directory),
                    ros_domain=config['simulation']['ros_domain'],
                    gazebo_port=config['simulation']['gazebo_port'],
                    warmup=config['simulation']['warmup'],
                    physics_seed=config['simulation']['physics_seed'],
                    real_time_factor=config['simulation']['real_time_factor'])
    tb = gazebo_assets(config)
    metadata['gazebo_assets_directory'] = str(tb)
    original = tb/'models/turtlebot3_burger/model.sdf'
    metadata['original_sdf_sha256'] = hashlib.sha256(original.read_bytes()).hexdigest()
    metadata['generated_sdf_sha256'] = generate_model(original, directory/'model.sdf', metadata['physical'])
    metadata['physics'] = {k:config['simulation'][k] for k in ('constraint_cfm','contact_surface_layer')}
    if 'solver_type' in config['simulation']:
        metadata['physics']['solver_type'] = config['simulation']['solver_type']
    generate_world(tb/'worlds/empty_world.world', directory/'world.world', metadata['real_time_factor'],
                   **metadata['physics'])
    controller = yaml.safe_load((PACKAGE_SOURCE/'config/controller_baseline.yaml').read_text())
    params = controller['sta_controller']['ros__parameters']
    params.update(metadata['gains'])
    params.update(metadata.get('controller_overrides', {}))
    params.update(experiment_duration=float(metadata['duration']), output_directory=str(directory),
                  use_sim_time=True, wall_timeout=2.0, publish_paths=True)
    metadata['controller_parameters'] = params
    metadata['source_hashes'] = {str(path.relative_to(PACKAGE_SOURCE)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (PACKAGE_SOURCE/'sta_controller').glob('*.py')}
    (directory/'controller.yaml').write_text(yaml.safe_dump(controller, sort_keys=False))
    (directory/'gazebo.yaml').write_text('gazebo:\n  ros__parameters:\n    publish_rate: 1000.0\n')
    dump(directory/'scenario.json', metadata)
    return metadata


def stop_process(process):
    if process.poll() is not None:
        return
    # ROS launch forwards SIGINT to its children. Sending it to the entire
    # process group first gives children two signals and races interpreter teardown.
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)


def run_experiment(definition, directory, config, resume=False):
    directory = Path(directory).resolve()
    if directory.exists():
        if resume and (directory/'metrics.json').exists():
            existing = json.loads((directory/'scenario.json').read_text())
            if any(existing[key] != definition[key] for key in ('id', 'seed', 'physical', 'gains', 'duration')):
                raise ValueError('Cannot resume a run with different scenario settings')
            expected_physics = {k:config['simulation'][k] for k in ('constraint_cfm','contact_surface_layer')}
            if 'solver_type' in config['simulation']:
                expected_physics['solver_type'] = config['simulation']['solver_type']
            if (existing.get('physics') != expected_physics or
                    any(existing.get(key)!=config['simulation'][key] for key in ('real_time_factor','physics_seed','warmup'))):
                raise ValueError('Cannot resume with different world physics, seed, warmup or simulation rate')
            for name in ('trajectory.py','super_twisting.py','turtlebot3_controller.py','simulation_model.py','simulation_interfaces.py'):
                key='sta_controller/'+name
                current_hash=hashlib.sha256((PACKAGE_SOURCE/key).read_bytes()).hexdigest()
                if existing.get('source_hashes',{}).get(key)!=current_hash:
                    raise ValueError(f'Cannot resume after changing {key}; use a fresh run directory')
            return json.loads((directory/'metrics.json').read_text())
        raise FileExistsError(f'Refusing to overwrite experiment {directory}')
    env = isolated_environment(config)
    port = config['simulation']['gazebo_port']
    try:
        connection = socket.create_connection(('127.0.0.1', port), timeout=0.2)
    except OSError:
        pass
    else:
        connection.close()
        raise RuntimeError('The isolated Phase 2 Gazebo master is already running')
    metadata = prepare_run(definition, directory, config)
    cmd = ['ros2', 'launch', 'sta_controller', 'sta_phase2.launch.py', 'run_directory:='+str(directory)]
    command_record(cmd, WORKSPACE, {k: env[k] for k in ('ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY', 'GAZEBO_MASTER_URI')})
    print(f"START {directory.name}: gains={metadata['gains']}, seed={metadata['seed']}", flush=True)
    wall_start = time.monotonic()
    failure = ''
    interruption = None
    with (directory/'launch.log').open('x') as log:
        process = subprocess.Popen(cmd, cwd=WORKSPACE, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            timeout = max(90, metadata['duration']*2.5+45)
            while process.poll() is None:
                statuses = list(directory.glob('sta_*.status.json'))
                if statuses:
                    # Leave the physics and observer running briefly after the
                    # controller's zero command to verify physical stopping.
                    time.sleep(0.3)
                    deadline=time.monotonic()+2.0
                    while time.monotonic()<deadline:
                        text=(directory/'launch.log').read_text()
                        if any('sta_phase2_controller-' in line and
                               ('has finished cleanly' in line or 'has died' in line)
                               for line in text.splitlines()):
                            break
                        time.sleep(.05)
                    break
                if (directory/'safety_abort.json').exists():
                    failure = json.loads((directory/'safety_abort.json').read_text())['reason']
                    break
                if (directory/'interface_fault.json').exists():
                    failure = json.loads((directory/'interface_fault.json').read_text())['reason']
                    break
                if metadata.get('probe') and (directory/'ground_truth.csv').exists():
                    # Probe duration is measured in simulation time from its first
                    # independent truth sample, with no trajectory controller.
                    lines = (directory/'ground_truth.csv').read_text().splitlines()
                    if len(lines) > 2 and float(lines[-1].split(',')[0])-float(lines[1].split(',')[0]) >= metadata['duration']:
                        break
                if time.monotonic()-wall_start > timeout:
                    failure = 'wall-time timeout'
                    break
                time.sleep(0.1)
        except BaseException as error:
            failure = 'runner interrupted' if isinstance(error,KeyboardInterrupt) else f'runner exception: {error}'
            interruption = error
        finally:
            stop_process(process)
    dump(directory/'execution.json', {'wall_seconds': time.monotonic()-wall_start,
                                     'launch_returncode': process.returncode, 'runner_failure': failure})
    # Stop is synchronous. Refuse to start another world if cleanup failed.
    try:
        connection = socket.create_connection(('127.0.0.1', port), timeout=0.2)
    except OSError:
        pass
    else:
        connection.close()
        raise RuntimeError('Gazebo did not close after experiment; refusing to leak state')
    metrics = evaluate_run(directory, config)
    if not metadata.get('probe'):
        audit=audit_run(directory)
        if not audit['passed']:
            metrics['result']='failed'
            metrics['failure_reason']=metrics.get('failure_reason') or 'recorded control-law audit failed'
            metrics['objective']=scenario_cost(metrics,config)
            dump(directory/'metrics.json',metrics)
    print(f"END {directory.name}: {metrics.get('result')}, true RMSE={metrics.get('true_position_rmse')}", flush=True)
    if interruption is not None:
        raise interruption
    return metrics


def read_csv(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return None
    if len(path.read_text().splitlines()) < 2:
        return None
    data = np.genfromtxt(path, delimiter=',', names=True)
    data = np.atleast_1d(data)
    return data if len(data) else None


def wrap_array(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def rms(values, times):
    if len(times) < 2 or times[-1] <= times[0]:
        return None
    return float(np.sqrt(np.trapz(np.asarray(values)**2, times)/(times[-1]-times[0])))


def align_truth(truth, origin_time, times):
    """Rigid world->encoder-zero transform, computed exclusively offline."""
    stamps = truth['sim_time']
    theta = np.unwrap(truth['theta_world'])
    x0, y0, theta0 = (float(np.interp(origin_time, stamps, values))
                       for values in (truth['x_world'], truth['y_world'], theta))
    x = np.interp(times, stamps, truth['x_world'])-x0
    y = np.interp(times, stamps, truth['y_world'])-y0
    c, s = math.cos(theta0), math.sin(theta0)
    return c*x+s*y, -s*x+c*y, wrap_array(np.interp(times, stamps, theta)-theta0), (x0, y0, theta0)


def evaluate_run(directory, config):
    directory = Path(directory)
    metadata = json.loads((directory/'scenario.json').read_text())
    execution = json.loads((directory/'execution.json').read_text())
    truth = read_csv(directory/'ground_truth.csv')
    control_files = list(directory.glob('sta_*.csv'))
    data = read_csv(control_files[0]) if len(control_files) == 1 else None
    metrics = {'id': metadata['id'], 'seed': metadata['seed'], 'gains': metadata['gains'],
               'run_directory': str(directory), 'failure_reason': execution['runner_failure'],
               'result': 'failed', 'wall_seconds': execution['wall_seconds']}
    if truth is None or len(truth) < 2:
        metrics['failure_reason'] = metrics['failure_reason'] or 'missing ground truth'
    elif metadata.get('probe'):
        metrics.update(result='completed' if not metrics['failure_reason'] else 'failed',
                       samples=len(truth), sim_seconds=float(truth['sim_time'][-1]-truth['sim_time'][0]),
                       displacement_x=float(truth['x_world'][-1]-truth['x_world'][0]),
                       displacement_y=float(truth['y_world'][-1]-truth['y_world'][0]),
                       peak_linear_speed=float(np.max(np.hypot(truth['vx_world'], truth['vy_world']))),
                       peak_angular_speed=float(np.max(np.abs(truth['omega_world']))))
        if metadata['probe']['mode'] == 'motor' and (directory/'encoder_origin.json').exists():
            origin = json.loads((directory/'encoder_origin.json').read_text())['sim_time']
            start = origin+metadata['probe']['start']
            speed = truth['vx_world']*np.cos(truth['theta_world'])+truth['vy_world']*np.sin(truth['theta_world'])
            target = metadata['probe']['command_v']
            crossing = {}
            for percent in (10, 90):
                indexes = np.where((truth['sim_time'] >= start)&(speed >= target*percent/100))[0]
                crossing[percent] = float(truth['sim_time'][indexes[0]]-start) if len(indexes) else None
            metrics['motor_step_delay_10_percent'] = crossing[10]
            metrics['motor_step_delay_90_percent'] = crossing[90]
            metrics['motor_rise_10_90_seconds'] = (crossing[90]-crossing[10]
                                                  if crossing[90] is not None and crossing[10] is not None else None)
    elif data is None or len(data) < 2 or not (directory/'encoder_origin.json').exists():
        metrics['failure_reason'] = metrics['failure_reason'] or 'missing tracking or encoder-origin data'
    else:
        status_files = list(directory.glob('sta_*.status.json'))
        status = json.loads(status_files[0].read_text()) if status_files else {}
        if not status.get('completed') or status.get('fault'):
            metrics['failure_reason'] = metrics['failure_reason'] or status.get('fault') or 'controller incomplete'
        origin_time = json.loads((directory/'encoder_origin.json').read_text())['sim_time']
        if not truth['sim_time'][0] <= origin_time <= truth['sim_time'][-1]:
            metrics['failure_reason'] = metrics['failure_reason'] or 'truth does not bracket encoder origin'
        t = data['sim_time']
        tx, ty, tt, origin = align_truth(truth, origin_time, t)
        estimated_error = np.hypot(data['xd']-data['x'], data['yd']-data['y'])
        true_error = np.hypot(data['xd']-tx, data['yd']-ty)
        true_heading_error = wrap_array(data['theta_d']-tt)
        localization = np.hypot(data['x']-tx, data['y']-ty)
        # Measurement-time localization separates odom drift from transport age.
        mx, my, mt, _ = align_truth(truth, origin_time, data['odom_stamp'])
        localization_measurement = np.hypot(data['x']-mx, data['y']-my)
        params = metadata['controller_parameters']
        residual_v = (data['v_cmd']-data['v_ref'])/params['max_linear_velocity']
        residual_w = (data['omega_cmd']-data['omega_ref'])/params['max_angular_velocity']
        oscillation = float((np.abs(np.diff(residual_v)).sum()+np.abs(np.diff(residual_w)).sum())/(t[-1]-t[0]))
        dv = np.abs(np.diff(data['v_cmd']))/data['dt'][1:]
        dw = np.abs(np.diff(data['omega_cmd']))/data['dt'][1:]
        violations = int(np.sum((dv > params['max_linear_acceleration']+1e-7) |
                                 (dw > params['max_angular_acceleration']+1e-7)))
        finite = all(np.all(np.isfinite(data[field])) for field in data.dtype.names)
        bound_violation = (np.any(np.abs(data['v_cmd']) > params['max_linear_velocity']+1e-9) or
                           np.any(np.abs(data['omega_cmd']) > params['max_angular_velocity']+1e-9) or
                           np.any(np.abs(data['v_cmd'])+.5*params['wheel_separation']*np.abs(data['omega_cmd']) > params['max_wheel_speed']+1e-9))
        reset_verified = bool(data['z1'][0] == 0 and data['z2'][0] == 0)
        if not finite or np.any(np.diff(t) <= 0) or violations or bound_violation or not reset_verified:
            metrics['failure_reason'] = metrics['failure_reason'] or 'nonfinite data, clock reversal or rate violation'
        if float(np.max(true_error)) > 0.5:
            metrics['failure_reason'] = metrics['failure_reason'] or 'true position error exceeded 0.5 m'
        metrics.update(samples=int(len(data)), sim_seconds=float(t[-1]-t[0]),
                       true_position_rmse=rms(true_error, t),
                       estimated_position_rmse=rms(estimated_error, t),
                       true_heading_rmse=rms(true_heading_error, t),
                       estimated_heading_rmse=rms(data['e3'], t),
                       true_max_position_error=float(np.max(true_error)),
                       true_final_position_error=float(true_error[-1]),
                       estimated_max_position_error=float(np.max(estimated_error)),
                       estimated_final_position_error=float(estimated_error[-1]),
                       true_max_heading_error=float(np.max(np.abs(true_heading_error))),
                       localization_rmse=rms(localization, t),
                       localization_measurement_time_rmse=rms(localization_measurement, t),
                       localization_final=float(localization[-1]),
                       velocity_saturation_percent=float(np.mean(data['velocity_limited'])*100),
                       rate_limiting_percent=float(np.mean(data['rate_limited'])*100),
                       oscillation_index=oscillation,
                       max_linear_command=float(np.max(np.abs(data['v_cmd']))),
                       max_angular_command=float(np.max(np.abs(data['omega_cmd']))),
                       max_linear_slew=float(np.max(dv)), max_angular_slew=float(np.max(dw)),
                       rate_violations=violations, control_dt_mean=float(np.mean(data['dt'])),
                       control_dt_min=float(np.min(data['dt'])), control_dt_max=float(np.max(data['dt'])),
                       max_odom_age=float(np.max(data['odom_age'])),
                       max_roll=float(np.max(np.abs(truth['roll']))), max_pitch=float(np.max(np.abs(truth['pitch']))),
                       truth_origin_world=list(origin), zero_command_sent=bool(status.get('zero_command_sent')))
        metrics.update(sta_reset_verified=reset_verified, command_bounds_verified=not bool(bound_violation))
        unique_odom=np.unique(data['odom_stamp'])
        metrics['observed_odometry_rate_hz']=float((len(unique_odom)-1)/(unique_odom[-1]-unique_odom[0]))
        metrics['observed_truth_rate_hz']=float((len(truth)-1)/(truth['sim_time'][-1]-truth['sim_time'][0]))
        metrics['real_time_factor_observed'] = float((t[-1]-t[0])/(data['wall_time'][-1]-data['wall_time'][0]))
        metrics['result'] = 'completed' if not metrics['failure_reason'] else 'failed'
        merged = np.column_stack([t, data['elapsed'], data['xd'], data['yd'], data['theta_d'],
                                  data['x'], data['y'], data['theta'], tx, ty, tt,
                                  estimated_error, true_error, true_heading_error,
                                  localization, localization_measurement])
        np.savetxt(directory/'aligned_tracking.csv', merged, delimiter=',', comments='',
                   header='sim_time,elapsed,xd,yd,theta_d,x_est,y_est,theta_est,x_true,y_true,theta_true,estimated_error,true_error,true_heading_error,localization_error,measurement_time_localization_error')
        metrics.update(recovery_metrics(metadata, data, true_error, estimated_error))
    force = read_csv(directory/'blower.csv')
    metrics['blower_requests'] = 0 if force is None else int(len(force))
    metrics['blower_accepted'] = 0 if force is None else int(np.sum(force['accepted']))
    if truth is not None and len(truth)>1:
        metrics['final_true_linear_speed'] = float(math.hypot(truth['vx_world'][-1],truth['vy_world'][-1]))
        metrics['final_true_angular_speed'] = float(abs(truth['omega_world'][-1]))
        metrics['physical_stop_observed'] = bool(metrics['final_true_linear_speed']<.005 and metrics['final_true_angular_speed']<.01)
    if metadata['physical']['blower']['enabled'] and metrics['blower_accepted'] == 0:
        metrics['result'] = 'failed'
        metrics['failure_reason'] = metrics['failure_reason'] or 'enabled blower applied no verified wrench'
    metrics['objective'] = scenario_cost(metrics, config)
    dump(directory/'metrics.json', metrics)
    return metrics


def recovery_metrics(metadata, data, true_error, estimated_error):
    blower = metadata['physical']['blower']
    if not blower['enabled']:
        return {}
    elapsed = data['elapsed']; end = blower['start']+blower['duration']
    result = {}
    before = (elapsed >= blower['start']-2)&(elapsed < blower['start'])
    during = (elapsed >= blower['start'])&(elapsed < end)
    after = elapsed >= end
    for name, errors in [('true', true_error), ('estimated', estimated_error)]:
        result[name+'_pre_blower_mean'] = float(np.mean(errors[before])) if np.any(before) else None
        result[name+'_during_blower_max'] = float(np.max(errors[during])) if np.any(during) else None
        result[name+'_recovery_seconds'] = None
        # Absolute recovery and return to a pre-disturbance error band are
        # separate questions when encoder bias already creates true path error.
        threshold = 0.02
        result[name+'_recovery_threshold_m'] = threshold
        for index in np.where(after)[0]:
            mask = (elapsed >= elapsed[index])&(elapsed <= elapsed[index]+2)
            if elapsed[-1] >= elapsed[index]+2 and np.all(errors[mask] <= threshold):
                result[name+'_recovery_seconds'] = float(elapsed[index]-end)
                break
        result[name+'_return_to_pre_band_seconds']=None
        band=(result[name+'_pre_blower_mean'] or 0)+.02
        for index in np.where(after)[0]:
            mask=(elapsed>=elapsed[index])&(elapsed<=elapsed[index]+2)
            if elapsed[-1]>=elapsed[index]+2 and np.all(errors[mask]<=band):
                result[name+'_return_to_pre_band_seconds']=float(elapsed[index]-end)
                break
    return result


def scenario_cost(metrics, config):
    objective = config['optimization']['objective']
    w, n = objective['weights'], objective['normalizers']
    # Missing/incomplete runs receive a failure penalty, never a zero cost.
    position = metrics.get('true_position_rmse')
    heading = metrics.get('true_heading_rmse')
    tracking = (w['position']*(n['position'] if position is None else position)/n['position']+
                w['heading']*(n['heading'] if heading is None else heading)/n['heading'])
    return float(tracking+w['oscillation']*metrics.get('oscillation_index', 0)/n.get('oscillation_rate',1.0)+
                 w['saturation']*metrics.get('velocity_saturation_percent', 0)/100+
                 w['rate_limiting']*metrics.get('rate_limiting_percent', 0)/100+
                 w['failure']*(metrics['result'] != 'completed'))


def audit_run(directory):
    """Independent offline audit of actual recorded equations and loaded gains."""
    directory=Path(directory)
    files=list(directory.glob('sta_*.csv'))
    result={'run_directory':str(directory),'passed':False,'checks':{}}
    if len(files)!=1 or read_csv(files[0]) is None or len(read_csv(files[0]))<2:
        result['reason']='No auditable controller samples'
        dump(directory/'audit.json',result);return result
    data=read_csv(files[0]);metadata=json.loads((directory/'scenario.json').read_text())
    actual=json.loads(files[0].with_suffix('.json').read_text())['parameters']
    checks=result['checks']
    checks['requested_gains_loaded']=all(actual[k]==metadata['gains'][k] for k in GAIN_NAMES)
    checks['finite_data']=all(np.all(np.isfinite(data[k])) for k in data.dtype.names)
    checks['monotonic_time']=bool(np.all(np.diff(data['sim_time'])>0))
    checks['positive_safe_dt']=bool(np.all((data['dt']>0)&(data['dt']<=actual['max_control_dt']+1e-10)))
    checks['states_reset']=bool(data['z1'][0]==0 and data['z2'][0]==0)
    close=lambda a,b:bool(np.max(np.abs(np.asarray(a)-np.asarray(b)))<1e-10)
    dx,dy=data['xd']-data['x'],data['yd']-data['y']
    checks['body_frame_errors']=bool(close(data['e1'],dx*np.cos(data['theta'])+dy*np.sin(data['theta'])) and
                                    close(data['e2'],-dx*np.sin(data['theta'])+dy*np.cos(data['theta'])))
    checks['wrapped_heading_error']=close(data['e3'],wrap_array(data['theta_d']-data['theta']))
    checks['sliding_surfaces']=bool(close(data['sigma1'],data['e1']) and close(data['sigma2'],data['e3']-
        np.arcsin(-np.clip(actual['delta2']*data['e2'],-actual['delta1'],actual['delta1']))))
    for index in (1,2):
        sigma=data[f'sigma{index}'];k1=actual['k11' if index==1 else 'k21'];k2=actual['k12' if index==1 else 'k22']
        checks[f'sta_channel_{index}']=close(data[f'u{index}'],-k1*np.sqrt(np.abs(sigma))*np.sign(sigma)+data[f'z{index}'])
        checks[f'euler_channel_{index}']=close(data[f'z{index}_next'],data[f'z{index}']-k2*np.sign(sigma)*data['dt'])
        checks[f'state_persistence_{index}']=close(data[f'z{index}'][1:],data[f'z{index}_next'][:-1])
    checks['raw_velocity_equations']=bool(close(data['v_raw'],data['v_ref']*np.cos(data['e3'])-data['u1']) and
                                          close(data['omega_raw'],data['omega_ref']-data['u2']))
    checks['command_bounds']=bool(np.max(np.abs(data['v_cmd']))<=actual['max_linear_velocity']+1e-10 and
        np.max(np.abs(data['omega_cmd']))<=actual['max_angular_velocity']+1e-10 and
        np.max(np.abs(data['v_cmd'])+.5*actual['wheel_separation']*np.abs(data['omega_cmd']))<=actual['max_wheel_speed']+1e-10)
    checks['command_slew']=bool(np.all(np.abs(np.diff(data['v_cmd']))<=actual['max_linear_acceleration']*data['dt'][1:]+1e-10) and
                               np.all(np.abs(np.diff(data['omega_cmd']))<=actual['max_angular_acceleration']*data['dt'][1:]+1e-10))
    aligned=read_csv(directory/'aligned_tracking.csv')
    metrics=json.loads((directory/'metrics.json').read_text())
    checks['true_rmse_matches_saved_data']=bool(aligned is not None and abs(rms(aligned['true_error'],aligned['sim_time'])-metrics['true_position_rmse'])<1e-10)
    origin=json.loads((directory/'encoder_origin.json').read_text())
    expected_source = ('joint positions and IMU orientation' if metadata.get('physical', {}).get('odometry_mode') == 'wheel_imu'
                       else 'joint positions only')
    checks['encoder_origin_independent']=origin.get('source')==expected_source
    result['passed']=all(checks.values());result['samples']=len(data)
    dump(directory/'audit.json',result)
    return result


def physics_checks(config, resume=False, output=None):
    output = Path(output or RESULTS/'2A_physics_validation/physical_checks_axis_aligned')
    output.mkdir(parents=True,exist_ok=True)
    tests = []
    for name, changes in [
            ('force_world_y_yaw0', {'friction': .02}),
            ('force_world_y_yaw90', {'friction': .02, 'initial_yaw': math.pi/2}),
            ('force_high_friction', {'friction': .8}),
            ('force_high_mass', {'friction': .02, 'mass_scale': 1.15})]:
        changes['blower'] = {'enabled': True, 'force': .8, 'start': 2., 'duration': .8,
                             'offset_from_com': [0,0,0]}
        definition = scenario(config, name, 5100, changes)
        definition['duration'] = 6.; definition['probe'] = {'mode': 'force'}
        tests.append(definition)
    for name, changes in [('motor_fast', {'motor_tau_v': .04, 'command_latency': 0.}),
                          ('motor_slow', {'motor_tau_v': .20, 'command_latency': 0.}),
                          ('motor_low_torque', {'motor_tau_v': .04, 'wheel_torque': .01, 'command_latency': 0.})]:
        definition = scenario(config, name, 5101, changes)
        definition['duration'] = 7.
        definition['probe'] = {'mode': 'motor', 'start': 2., 'duration': 2., 'command_v': .18}
        tests.append(definition)
    dump(output/'physical_probe_definitions.json', tests)
    results = [run_experiment(d, output/d['id'], config, resume) for d in tests]
    lookup = {r['id']: r for r in results}
    checks = {
        'world_y_force_moves_positive_y_at_yaw0': lookup['force_world_y_yaw0']['displacement_y'] > .02,
        'world_y_force_moves_positive_y_at_yaw90': lookup['force_world_y_yaw90']['displacement_y'] > .02,
        'friction_changes_displacement': abs(lookup['force_high_friction']['displacement_y']) < abs(lookup['force_world_y_yaw0']['displacement_y'])*.5,
        'mass_changes_response': abs(lookup['force_high_mass']['displacement_y']-lookup['force_world_y_yaw0']['displacement_y']) > .001,
        'motor_lag_changes_rise': (lookup['motor_slow']['motor_rise_10_90_seconds'] or 0) > (lookup['motor_fast']['motor_rise_10_90_seconds'] or math.inf),
        'torque_limit_changes_rise': (lookup['motor_low_torque']['motor_rise_10_90_seconds'] or 0) > (lookup['motor_fast']['motor_rise_10_90_seconds'] or math.inf),
    }
    dump(output/'physical_probe_summary.json', {'results': results, 'checks': checks})
    print('Physical checks:', checks, flush=True)
    return checks


def aggregate_cost(results, config):
    scores = [scenario_cost(r,config) for r in results]
    fraction = config['optimization']['objective']['worst_case_fraction']
    return float((1-fraction)*np.mean(scores)+fraction*max(scores))


def optimize_gains(config, resume=False):
    import random
    output = RESULTS/'2C_gain_optimization'
    if not (DOMAIN_RUNS/'summary.json').exists():
        raise RuntimeError('Complete Phase 2B before optimizing gains')
    if (output/'design.json').exists() and not resume:
        raise FileExistsError('Optimization results exist; use --resume with identical settings')
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(config['optimization']['seed'])
    bounds = config['optimization']['gain_bounds']
    if config['optimization']['candidates']<2:
        raise ValueError('Gain optimization requires baseline plus at least one candidate')
    if any(not 0<interval[0]<=interval[1] for interval in bounds.values()):
        raise ValueError('Gain bounds must be ordered and strictly positive')
    candidates = [dict(BASELINE_GAINS), dict(zip(GAIN_NAMES, (.08,.005,.24,.015))),
                  dict(zip(GAIN_NAMES, (.06,.003,.18,.008)))]
    while len(candidates) < config['optimization']['candidates']:
        candidates.append({name: math.exp(rng.uniform(math.log(bounds[name][0]),math.log(bounds[name][1])))
                           for name in GAIN_NAMES})
    candidates = candidates[:config['optimization']['candidates']]
    train_lookup = {d['id']:d for d in controlled_scenarios(config)}
    training = [train_lookup[name] for name in config['optimization']['train_ids']]
    # Held-out definitions are fixed now but no held-out measurements are read
    # until candidate selection has been frozen below.
    validation = [randomized_scenario(config, seed, 'validation')
                  for seed in config['optimization']['validation_seeds']]
    if {d['seed'] for d in training}&{d['seed'] for d in validation}:
        raise ValueError('Training and validation seeds must be disjoint')
    dump(output/'design.json', {'method': 'bounded seeded log-random search with baseline and two lower-gain anchors',
                                'seed': config['optimization']['seed'], 'bounds': bounds,
                                'candidates': candidates, 'training': training, 'validation': validation,
                                'objective': config['optimization']['objective']})
    history = []
    for index, gains in enumerate(candidates):
        runs = []
        for definition in training:
            definition = deepcopy(definition); definition['gains'] = gains
            baseline_run = DOMAIN_RUNS/definition['id']
            if index == 0 and (baseline_run/'metrics.json').exists():
                # Reuse only an exact matching already completed baseline trial.
                saved = json.loads((baseline_run/'scenario.json').read_text())
                if any(saved[k] != definition[k] for k in ('id','seed','gains','physical','duration')):
                    raise ValueError('Training baseline metadata does not match Phase 2B')
                metrics = json.loads((baseline_run/'metrics.json').read_text())
                if not audit_run(baseline_run)['passed']:
                    raise RuntimeError('A reused baseline log failed the independent mathematical audit')
            else:
                metrics = run_experiment(definition, output/f'train_candidate_{index:02d}'/definition['id'], config, resume)
            runs.append(metrics)
            if index==1 and len(runs)==2:
                dump(output/'pilot.json',{'candidate':gains,'scenarios':[r['id'] for r in runs],
                    'objectives':[scenario_cost(r,config) for r in runs],
                    'command_bounds_valid':all(r.get('command_bounds_verified',False) for r in runs),
                    'rate_violations':sum(r.get('rate_violations',0) for r in runs),
                    'policy':'First two lower-gain Gazebo training trials; no held-out data accessed.'})
        history.append({'candidate': index, 'gains': gains, 'aggregate_objective': aggregate_cost(runs, config),
                        'runs': runs})
        dump(output/'history.json', history)
        print(f'CANDIDATE {index}: robust objective {history[-1]["aggregate_objective"]:.6f}', flush=True)
    # Select the best alternative solely on training Gazebo results.
    best = min(history[1:], key=lambda h:h['aggregate_objective'])
    freeze = {'candidate': best['candidate'], 'gains': best['gains'],
              'training_objective': best['aggregate_objective'],
              'baseline_training_objective': history[0]['aggregate_objective'],
              'frozen_utc': datetime.now(timezone.utc).isoformat()}
    frozen_file=output/'candidate_frozen_before_validation.json'
    if frozen_file.exists() and resume:
        original=json.loads(frozen_file.read_text())
        if original['gains']!=freeze['gains'] or original['candidate']!=freeze['candidate']:
            raise ValueError('Refusing to change a candidate after held-out validation has begun')
    else:
        dump(frozen_file, freeze)
    held_out = {'baseline': [], 'candidate': []}
    for label, gains in [('baseline',BASELINE_GAINS),('candidate',best['gains'])]:
        for definition in validation:
            definition = deepcopy(definition);definition['gains'] = dict(gains)
            held_out[label].append(run_experiment(definition, output/f'held_out_{label}'/definition['id'],config,resume))
    baseline_loss, candidate_loss = (aggregate_cost(held_out[label],config) for label in ('baseline','candidate'))
    baseline_failures = sum(r['result']!='completed' for r in held_out['baseline'])
    candidate_failures = sum(r['result']!='completed' for r in held_out['candidate'])
    safe = all(r.get('command_bounds_verified',False) and not r.get('rate_violations',1)
               for r in held_out['candidate'])
    def worst(label,key):
        return max(r[key] for r in held_out[label]) if all(r.get(key) is not None for r in held_out[label]) else None
    worst_rmse_baseline=worst('baseline','true_position_rmse')
    worst_rmse_candidate=worst('candidate','true_position_rmse')
    worst_error_baseline=worst('baseline','true_max_position_error')
    worst_error_candidate=worst('candidate','true_max_position_error')
    noninferior=(all(v is not None for v in (worst_rmse_baseline,worst_rmse_candidate,worst_error_baseline,worst_error_candidate)) and
                 worst_rmse_candidate<=1.05*worst_rmse_baseline and worst_error_candidate<=1.10*worst_error_baseline)
    accepted = (best['aggregate_objective'] < .98*history[0]['aggregate_objective'] and
                candidate_loss < .98*baseline_loss and candidate_failures <= baseline_failures and safe and noninferior)
    selected = dict(best['gains'] if accepted else BASELINE_GAINS)
    selection = {'accepted_optimized_gains': bool(accepted), 'selected_gains': selected,
                 'candidate_gains': best['gains'], 'baseline_gains': BASELINE_GAINS,
                 'baseline_validation_objective': baseline_loss, 'candidate_validation_objective':candidate_loss,
                 'baseline_validation_failures':baseline_failures, 'candidate_validation_failures':candidate_failures,
                 'acceptance_policy':'At least 2% aggregate improvement on training AND held-out Gazebo; no added failures or command/rate violations; worst true RMSE no more than 5% worse and maximum true error no more than 10% worse',
                 'worst_true_rmse_baseline':worst_rmse_baseline,'worst_true_rmse_candidate':worst_rmse_candidate,
                 'worst_true_error_baseline':worst_error_baseline,'worst_true_error_candidate':worst_error_candidate,
                 'noninferiority_check':bool(noninferior),
                 'held_out':held_out, 'formal_stability_certification':False}
    dump(output/'selection.json',selection)
    robust = yaml.safe_load((PACKAGE_SOURCE/'config/controller_baseline.yaml').read_text())
    robust['sta_controller']['ros__parameters'].update(selected)
    (PACKAGE_SOURCE/'config/controller_robust.yaml').write_text(
        '# Selected using saved Gazebo training and held-out results; no LMI certificate.\n'+
        '# Baseline controller.yaml and controller_baseline.yaml remain unchanged.\n'+
        yaml.safe_dump(robust,sort_keys=False))
    print(json.dumps({k:v for k,v in selection.items() if k!='held_out'},indent=2),flush=True)
    return selection


def blower_experiments(config,resume=False):
    output=RESULTS/'2D_blower_tests';output.mkdir(parents=True,exist_ok=True)
    selection_file=RESULTS/'2C_gain_optimization/selection.json'
    if not selection_file.exists():
        raise RuntimeError('Complete training and held-out validation before blower experiments')
    if (output/'scenario_definitions.json').exists() and not resume:
        raise FileExistsError('Blower results exist; use --resume with identical settings')
    gains=json.loads(selection_file.read_text())['selected_gains']
    definitions=[]
    cases=[('D0_off',{},{}),
           ('D1_weak',{}, {'enabled':True,'force':.5}),
           ('D2_moderate',{}, {'enabled':True,'force':2.}),
           ('D3_stronger',{}, {'enabled':True,'force':6.}),
           ('D4_world_x',{}, {'enabled':True,'force':2.,'direction':[1,0,0]}),
           ('D4_yaw_offset',{}, {'enabled':True,'force':2.,'offset_from_com':[.06,0,.03]}),
           ('D5_low_friction',{'friction':.25}, {'enabled':True,'force':3.}),
           ('D6_latency',{'motor_tau_v':.14,'motor_tau_w':.18,'command_latency':.06,'odometry_delay':.07}, {'enabled':True,'force':2.}),
           ('D6_combined',{'friction':.4,'radius_scale':1.02,'separation_scale':.97,
                           'encoder_increment_noise':.001}, {'enabled':True,'force':2.})]
    for i,(name,changes,blower) in enumerate(cases):
        changes=dict(changes);changes['blower']=blower
        definition=scenario(config,name,6100+i,changes);definition['gains']=dict(gains)
        definitions.append(definition)
    if gains != BASELINE_GAINS:
        for definition in definitions[-2:]:
            baseline=deepcopy(definition);baseline['id']+='_baseline';baseline['gains']=dict(BASELINE_GAINS)
            definitions.append(baseline)
    dump(output/'scenario_definitions.json',definitions)
    results=[run_experiment(d,output/d['id'],config,resume) for d in definitions]
    off=next((r for r in results if r['id']=='D0_off'),None)
    if off and (Path(off['run_directory'])/'aligned_tracking.csv').exists():
        off_meta=json.loads((Path(off['run_directory'])/'scenario.json').read_text())
        off_physical={k:v for k,v in off_meta['physical'].items() if k!='blower'}
        base=read_csv(Path(off['run_directory'])/'aligned_tracking.csv')
        for result in results:
            directory=Path(result['run_directory']);metadata=json.loads((directory/'scenario.json').read_text())
            if result['id']=='D0_off' or result['gains']!=off['gains'] or {k:v for k,v in metadata['physical'].items() if k!='blower'}!=off_physical:
                continue
            data=read_csv(directory/'aligned_tracking.csv')
            if data is None:continue
            dx=data['x_true']-np.interp(data['elapsed'],base['elapsed'],base['x_true'])
            dy=data['y_true']-np.interp(data['elapsed'],base['elapsed'],base['y_true'])
            deviation=np.hypot(dx,dy);elapsed=data['elapsed']
            end=metadata['physical']['blower']['start']+metadata['physical']['blower']['duration']
            result.update(matched_off_id='D0_off',matched_off_max_deviation_m=float(np.max(deviation)),
                          matched_off_final_deviation_m=float(deviation[-1]),matched_off_recovery_seconds=None)
            for index in np.where(elapsed>=end)[0]:
                mask=(elapsed>=elapsed[index])&(elapsed<=elapsed[index]+2)
                if elapsed[-1]>=elapsed[index]+2 and np.all(deviation[mask]<=.02):
                    result['matched_off_recovery_seconds']=float(elapsed[index]-end);break
            np.savetxt(directory/'paired_off_deviation.csv',np.column_stack([elapsed,dx,dy,deviation]),
                       delimiter=',',comments='',header='elapsed,dx_true_vs_off,dy_true_vs_off,deviation_m')
            dump(directory/'metrics.json',result)
    dump(output/'summary.json',results)
    return results


def main(args=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['nominal', 'physics-checks', 'randomization', 'optimize', 'blower', 'report', 'evaluate', 'audit'], required=True)
    parser.add_argument('--duration', type=float, help='Explicitly shorten runs for debugging; saved in metadata')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parsed = parser.parse_args(args)
    config = read_config(PACKAGE_SOURCE)
    if parsed.duration is not None:
        if parsed.duration <= 0:
            parser.error('duration must be positive')
        config['simulation']['duration'] = parsed.duration
    command_record([sys.executable, *sys.argv], Path.cwd())
    if parsed.mode == 'nominal':
        definition = scenario(config, 'nominal', 1100)
        directory = parsed.output or RESULTS/'2A_physics_validation/nominal_timing_verified'
        result = run_experiment(definition, directory, config, parsed.resume)
        print(json.dumps(result, indent=2))
    elif parsed.mode == 'randomization':
        definitions = controlled_scenarios(config)+[randomized_scenario(config, 2100+i) for i in range(8)]
        proof=RESULTS/'2A_physics_validation/physical_checks_axis_aligned/physical_probe_summary.json'
        if not proof.exists() or not all(json.loads(proof.read_text())['checks'].values()):
            raise RuntimeError('Complete --mode physics-checks successfully before randomization')
        output = parsed.output or DOMAIN_RUNS
        output.mkdir(parents=True, exist_ok=True)
        dump(output/'scenario_definitions.json', definitions)
        results = [run_experiment(d, output/d['id'], config, parsed.resume) for d in definitions]
        dump(output/'summary.json', results)
    elif parsed.mode == 'evaluate':
        if parsed.output is None:
            parser.error('evaluate requires --output pointing to a saved run directory')
        print(json.dumps(evaluate_run(parsed.output, config), indent=2))
    elif parsed.mode == 'physics-checks':
        physics_checks(config,parsed.resume,parsed.output)
    elif parsed.mode == 'optimize':
        optimize_gains(config,parsed.resume)
    elif parsed.mode == 'blower':
        blower_experiments(config,parsed.resume)
    elif parsed.mode == 'audit':
        directories=[parsed.output] if parsed.output else [p.parent for p in RESULTS.rglob('scenario.json') if (p.parent/'metrics.json').exists()]
        audits=[audit_run(p) for p in directories if not json.loads((p/'scenario.json').read_text()).get('probe')]
        dump(RESULTS/'audit_summary.json',audits)
        print(f'Audited {len(audits)} controller logs; {sum(a["passed"] for a in audits)} passed.')
    else:
        from .phase2_report import generate_report
        generate_report(config)


if __name__ == '__main__':
    main()
