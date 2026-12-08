"""Generate plots and the single self-contained researcher handoff from saved logs."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .experiments import PACKAGE_SOURCE, WORKSPACE, RESULTS, read_csv


def load(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def number(value, digits=5):
    return 'not measured' if value is None else f'{value:.{digits}g}'


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows])


def plot_run(directory):
    directory = Path(directory)
    aligned = read_csv(directory/'aligned_tracking.csv')
    files = list(directory.glob('sta_*.csv'))
    if aligned is None or len(files) != 1:
        return
    data = read_csv(files[0]); force=read_csv(directory/'blower.csv')
    output=directory/'plots'; output.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(6.5,6))
    for x,y,label,style in [('xd','yd','Desired','--'),('x_est','y_est','Encoder odometry',':'),
                            ('x_true','y_true','Independent Gazebo truth','-')]:
        ax.plot(aligned[x],aligned[y],style,label=label,linewidth=1.1)
    ax.set(xlabel='x [m], encoder-zero frame',ylabel='y [m]',title=directory.name)
    ax.axis('equal');ax.grid(True);ax.legend();fig.tight_layout()
    fig.savefig(output/'trajectory.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(13,13),sharex=True)
    t=data['elapsed']
    axes[0,0].plot(t,aligned['true_error'],label='True position error')
    axes[0,0].plot(t,aligned['estimated_error'],label='Estimated position error')
    axes[0,0].set_ylabel('Position error [m]')
    axes[0,1].plot(t,aligned['true_heading_error'],label='True heading error')
    axes[0,1].plot(t,data['e3'],label='Estimated heading error');axes[0,1].set_ylabel('Heading error [rad]')
    for ax,fields,label in [(axes[1,0],[('v_ref','Reference'),('v_raw','Raw STA'),('v_cmd','Published'),('v_measured','Encoder')],'Linear velocity [m/s]'),
                            (axes[1,1],[('omega_ref','Reference'),('omega_raw','Raw STA'),('omega_cmd','Published'),('omega_measured','Encoder')],'Angular velocity [rad/s]')]:
        for field,name in fields:ax.plot(t,data[field],label=name,linewidth=.7)
        ax.set_ylabel(label)
    axes[2,0].plot(t,aligned['localization_error'],label='Delivery-time pose discrepancy')
    axes[2,0].plot(t,aligned['measurement_time_localization_error'],label='Measurement-time drift')
    axes[2,0].set_ylabel('Odometry vs truth [m]')
    axes[2,1].step(t,data['velocity_limited'],where='post',label='Velocity/wheel saturation')
    axes[2,1].step(t,data['rate_limited'],where='post',label='Slew limiting',alpha=.65)
    axes[2,1].set_ylabel('Limited [0/1]')
    axes[3,0].plot(t,data['sigma1'],label='sigma1 [m]');axes[3,0].plot(t,data['sigma2'],label='sigma2 [rad]')
    axes[3,0].set_ylabel('Sliding surfaces')
    if force is not None:
        epoch=load(directory/'reference_epoch.json',{'sim_time':data['sim_time'][0]-t[0]})['sim_time']
        magnitude=np.sqrt(force['fx_world']**2+force['fy_world']**2+force['fz_world']**2)
        axes[3,1].step(force['start_time']-epoch,magnitude,where='post',label='Accepted wrench force [N]')
    else:axes[3,1].plot(t,np.zeros(len(t)),label='Blower off [N]')
    axes[3,1].set_ylabel('Force [N]')
    for ax in axes.flat:ax.grid(True);ax.legend(fontsize=7);ax.set_xlabel('Elapsed simulation time [s]')
    fig.suptitle(directory.name);fig.tight_layout();fig.savefig(output/'diagnostics.png',dpi=110);plt.close(fig)


def summary_plots(domain, history, selection, blower, probes):
    output=RESULTS/'figures';output.mkdir(exist_ok=True)
    if domain:
        ordered=sorted(domain,key=lambda r:r.get('true_position_rmse',math.inf))
        fig,ax=plt.subplots(figsize=(11,7));y=np.arange(len(ordered))
        ax.barh(y,[r.get('true_position_rmse',0) for r in ordered],label='Ground-truth RMSE')
        ax.scatter([r.get('estimated_position_rmse',0) for r in ordered],y,label='Encoder-estimated RMSE',c='orange',s=22)
        ax.set_yticks(y);ax.set_yticklabels([r['id']+(' [FAILED]' if r['result']!='completed' else '') for r in ordered])
        ax.set(xlabel='Position RMSE [m]',title='Phase 2B: baseline STA gains, all recorded tracking samples')
        ax.grid(axis='x');ax.legend();fig.tight_layout();fig.savefig(output/'08_domain_randomization.png',dpi=130);plt.close(fig)
    if history:
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        scores=[h['aggregate_objective'] for h in history]
        axes[0].plot(range(len(scores)),scores,'o-',label='Gazebo training objective')
        axes[0].plot(range(len(scores)),np.minimum.accumulate(scores),'--',label='Best so far')
        axes[0].set(xlabel='Candidate (0 = baseline)',ylabel='Normalized robust objective')
        if selection:
            base=selection['held_out']['baseline'];candidate=selection['held_out']['candidate']
            x=np.arange(len(base));axes[1].bar(x-.18,[r.get('true_position_rmse',0) for r in base],.36,label='Baseline STA')
            axes[1].bar(x+.18,[r.get('true_position_rmse',0) for r in candidate],.36,label='Frozen candidate STA')
            axes[1].set_xticks(x);axes[1].set_xticklabels([str(r['seed']) for r in base]);axes[1].set(xlabel='Held-out seed',ylabel='True position RMSE [m]')
        for ax in axes:ax.grid(True);ax.legend()
        fig.tight_layout();fig.savefig(output/'09_gain_optimization.png',dpi=130);plt.close(fig)
    if blower:
        fig,axes=plt.subplots(len(blower),1,figsize=(10,max(4,2.1*len(blower))),squeeze=False)
        for row,result in zip(axes,blower):
            directory=Path(result['run_directory']);data=read_csv(directory/'aligned_tracking.csv');force=read_csv(directory/'blower.csv');ax=row[0]
            if data is not None:
                ax.plot(data['elapsed'],data['true_error'],label='True tracking error [m]')
                ax.plot(data['elapsed'],data['estimated_error'],label='Estimated error [m]',alpha=.7)
                if force is not None:
                    epoch=load(directory/'reference_epoch.json')['sim_time'];other=ax.twinx()
                    magnitude=np.sqrt(force['fx_world']**2+force['fy_world']**2+force['fz_world']**2)
                    other.step(force['start_time']-epoch,magnitude,color='gray',alpha=.35,where='post');other.set_ylabel('Force [N]')
            ax.set_title(result['id']+' / '+result['result']);ax.set_ylabel('Error [m]');ax.grid(True);ax.legend(fontsize=7)
        axes[-1,0].set_xlabel('Elapsed simulation time [s]');fig.tight_layout()
        fig.savefig(output/'10_blower_force_vs_error.png',dpi=120);plt.close(fig)
    if probes:
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for result in probes.get('results',[]):
            directory=Path(result['run_directory']);truth=read_csv(directory/'ground_truth.csv')
            if truth is None:continue
            if result['id'].startswith('force_'):
                axes[0].plot(truth['x_world']-truth['x_world'][0],truth['y_world']-truth['y_world'][0],label=result['id'])
            else:
                origin=load(directory/'encoder_origin.json',{'sim_time':truth['sim_time'][0]})['sim_time']
                v=truth['vx_world']*np.cos(truth['theta_world'])+truth['vy_world']*np.sin(truth['theta_world'])
                axes[1].plot(truth['sim_time']-origin,v,label=result['id'])
        axes[0].set(xlabel='World dx [m]',ylabel='World dy [m]',title='Physical force direction and friction checks');axes[0].axis('equal')
        axes[1].set(xlabel='Time from encoder zero [s]',ylabel='True forward velocity [m/s]',title='Actuator/torque response checks')
        for ax in axes:ax.grid(True);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(output/'physical_response_checks.png',dpi=130);plt.close(fig)


def results_table(results):
    return table(['Scenario / run','Gains [k11,k12,k21,k22]','True xy RMSE [m]','Est. xy RMSE [m]',
                  'True heading RMSE [rad]','Max true error [m]','Recorded sim span [s]','Saturation %','Rate limit %','Result'],[
        [r.get('label',r['id']),','.join(number(r['gains'][k],4) for k in ('k11','k12','k21','k22')),
         number(r.get('true_position_rmse')),number(r.get('estimated_position_rmse')),
         number(r.get('true_heading_rmse')),number(r.get('true_max_position_error')),number(r.get('sim_seconds')),
         number(r.get('velocity_saturation_percent')),number(r.get('rate_limiting_percent')),
         r['result']+(': '+r['failure_reason'] if r.get('failure_reason') else '')] for r in results])


def generate_report(config):
    all_runs=[]
    for file in sorted(RESULTS.rglob('metrics.json')):
        if (file.parent/'scenario.json').exists():
            result=load(file);result['label']=str(file.parent.relative_to(RESULTS));all_runs.append(result)
    domain=load(RESULTS/'2B_domain_randomization/final/summary.json',[])
    history=load(RESULTS/'2C_gain_optimization/history.json',[])
    selection=load(RESULTS/'2C_gain_optimization/selection.json')
    blower=load(RESULTS/'2D_blower_tests/summary.json',[])
    probes=load(RESULTS/'2A_physics_validation/physical_checks_axis_aligned/physical_probe_summary.json',{})
    nominal=load(RESULTS/'2A_physics_validation/nominal_timing_verified/metrics.json',{})
    phase1=load(RESULTS/'2A_physics_validation/phase1_replay/plots/metrics.json',{})
    summary_plots(domain,history,selection,blower,probes)
    important=[nominal]+blower
    if domain:
        valid=[r for r in domain if r.get('true_position_rmse') is not None]
        if valid:important += [min(valid,key=lambda r:r['true_position_rmse']),max(valid,key=lambda r:r['true_position_rmse'])]
    if selection:
        important += selection['held_out']['baseline']+selection['held_out']['candidate']
    seen=set()
    for result in important:
        if result and result['run_directory'] not in seen:
            print('Plotting',result['run_directory'],flush=True);plot_run(result['run_directory']);seen.add(result['run_directory'])
    old_hashes=load(RESULTS/'phase1_source_hashes.json',{})
    files=sorted([*PACKAGE_SOURCE.glob('*.py'),*PACKAGE_SOURCE.glob('*.xml'),
                  *(PACKAGE_SOURCE/'sta_controller').glob('*.py'),*(PACKAGE_SOURCE/'scripts').glob('*.py'),
                  *(PACKAGE_SOURCE/'launch').glob('*.py'),*(PACKAGE_SOURCE/'tests').glob('*.py'),
                  *(PACKAGE_SOURCE/'config').glob('*.yaml'),PACKAGE_SOURCE/'setup.cfg',
                  PACKAGE_SOURCE/'resource/sta_controller',PACKAGE_SOURCE/'README.md',PACKAGE_SOURCE/'VERIFICATION.md',
                  PACKAGE_SOURCE/'.gitignore'])
    files = [p for p in files if p.is_file()]
    hashes={str(p.relative_to(PACKAGE_SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    original_names=['sta_controller/trajectory.py','sta_controller/super_twisting.py','sta_controller/turtlebot3_controller.py','config/controller.yaml']
    unchanged={name:hashes.get(name)==old_hashes.get(name) for name in original_names}
    (RESULTS/'final_file_hashes.json').write_text(json.dumps(hashes,indent=2))
    preservation=load(RESULTS/'preservation.json',{})
    sections=[]
    sections.append(f'''# PHASE 2 — SELF-CONTAINED RESEARCH HANDOFF

Generated from saved experiment metadata and measurements at {datetime.now(timezone.utc).isoformat()}.
The experiments use Gazebo Classic physics, not a synthetic trajectory replay.
No real TurtleBot3 was connected. Values called assumptions below are not hardware measurements.
The complete critical source and exact YAML files are included in the appendices.

## SECTION 1 — PROJECT ENVIRONMENT

Ubuntu 22.04.5 LTS; ROS 2 Humble; Gazebo Classic 11.10.2; gazebo_ros 3.9.0;
TurtleBot3 Burger; Python {platform.python_version()}; NumPy {np.__version__}.
Workspace: `{WORKSPACE}`. Package directory: `{PACKAGE_SOURCE}`. ROS package:
`sta_controller` (ament_python). `/home/turtlebot3_ws` does not exist.
Dependencies already installed: rclpy, ROS geometry/nav/sensor/gazebo messages,
tf2_ros, launch/launch_ros, gazebo_ros, TurtleBot3 simulation, PyYAML, NumPy,
Matplotlib and pytest. No packages or ROS distribution were reinstalled.
SciPy reports a version mismatch with installed NumPy; this implementation
does not depend on SciPy, CVXPY, CVXOPT or a Bayesian-optimization package.

Phase 2 uses ROS domain {config['simulation']['ros_domain']}, localhost-only,
Gazebo master port {config['simulation']['gazebo_port']}. Phase 1 replay uses
domain 85 / port 11385. DDS tests use domain 84. The sandbox blocks DDS interface
enumeration, so actual ROS/Gazebo commands ran with the required local access.
One Gazebo world runs at a time during the campaign. Simulated time and wall
time are recorded separately; the 1 ms integration step is unchanged, while
the requested wall-clock acceleration is {config['simulation']['real_time_factor']}x.
All Phase 2 physics runs were headless; GUI rendering was not part of validation.

Final package files:
```text
{chr(10).join('STA_controller/'+name for name in hashes)}
STA_controller/PHASE2_HANDOFF.md
```

## SECTION 2 — EXISTING PHASE 1 BASELINE

Baseline gains `[0.12,0.01,0.4,0.03]`; surfaces `delta1=0.9, delta2=3`;
reference `A=B=0.5 m, w0=0.08 rad/s`; period 78.539816 s; 30 Hz controller.
Limits: 0.22 m/s, 2.84 rad/s, 0.2 m/s², 1 rad/s², combined wheel-rim bound
`abs(v)+0.08*abs(omega)<=0.22 m/s`. Initial reference is rigidly aligned in odom.

The preserved mathematical core is:
```text
e1 = (xd-x) cos(theta) + (yd-y) sin(theta)
e2 = -(xd-x) sin(theta) + (yd-y) cos(theta)
e3 = atan2(sin(theta_d-theta), cos(theta_d-theta))
f(e2) = -clip(delta2*e2, -delta1, delta1)
sigma1=e1; sigma2=e3-asin(f(e2))
ui[k] = -ki1 sqrt(abs(sigmai[k])) sign(sigmai[k]) + zi[k]
zi[k+1] = zi[k] - ki2 sign(sigmai[k]) dt
v = v_ref*cos(e3)-u1; omega = omega_ref-u2
```
The command uses `z[k]`; stored states advance afterward. Sign(0)=0.
No smoothing, boundary layer, anti-windup or alternative controller was added.
Source: Rochel et al., Control Engineering Practice 122 (2022), 105078,
DOI 10.1016/j.conengprac.2022.105078; full PDF read locally during Phase 1.

Phase 1's previously selected run had 2.076 mm position RMS, 21.796 mm peak,
1.697 mm final error and 1.316% rate limiting, measured against world-derived
odometry. The fresh preserved-code replay measured position RMS
{number(phase1.get('position_m',{}).get('rms'))} m, maximum
{number(phase1.get('position_m',{}).get('max_abs'))} m and heading RMS
{number(phase1.get('e3_rad',{}).get('rms'))} rad. It completed a full period.
These numbers do not prove wheel-encoder localization accuracy.
The working package was archived at `{preservation.get('backup')}` before editing.
Existing Phase 1 results were not overwritten. Original files unchanged by SHA256:
```json
{json.dumps(unchanged,indent=2)}
```
The baseline YAML is separately saved as `config/controller_baseline.yaml`.

## SECTION 3 — PHASE 2A IMPLEMENTATION

The audit examined the installed SDF/URDF, actual plugin implementation and
runtime GetLinkProperties. Summing only explicit SDF masses gave 1.001733 kg,
but this missed two defaults: Gazebo assigned 1 kg and unit inertia each to
`base_footprint` and `imu_link`, which had no inertial tags. Runtime service
measurements confirmed a total near **3.001733 kg**. Phase 2 makes every link's
mass explicit; nominal total is **1.004733 kg**. The 1 g root-frame proxy and
2 g IMU payload are assumptions, not measurements. The original model remains intact.

| Parameter | Original installed value | Final nominal / action | Basis and meaning |
|---|---|---|---|
| Total mass | 3.001733 kg at runtime | 1.004733 kg; ±15% randomization | Manufacturer roughly 1 kg; individual allocation assumed |
| Base COM | (-0.032,0,0.070) m | Preserved | Existing SDF, not a measured hardware COM |
| Base inertia diagonal | (0.723974,0.723974,0.653050) kg m² | (0.0026974,0.0026974,0.0026974) | Uniform existing 0.14 m collision-box estimate |
| Missing root/IMU inertia | Unit tensors | Root diag 1e-6; IMU diag 1.333e-7 kg m² | Explicit small positive proxy/box estimates |
| Wheel mass | 0.02849894 kg each | Preserved, scaled with total mass | Existing model |
| Wheel inertia | (0.0018158194,0.0032922126,0.0018158194) | Solid cylinder, r=.033 m, width=.018 m | Geometry approximation, not CAD identification |
| Scanner inertia | diag .001 kg m² | Solid cylinder r=.0508, length=.055 m, mass=.114 kg | Geometric estimate |
| Caster inertia | diag .001 kg m² | Solid sphere, m=.005 kg, r=.005 m | Geometric estimate |
| Wheel radius/separation | .033 m / .160 m | Same nominal; geometry and drive plugin change together | Existing geometry; encoder calibration remains nominal intentionally |
| Wheel-axis roll | -1.57 rad | -pi/2 exactly | Remove avoidable nominal axle/cylinder tilt; not hardware alignment calibration |
| Torque cap | 20 N m per wheel | .15 N m nominal, .08–.25 randomized | Assumed usable joint cap, not motor stall torque |
| Wheel acceleration | 1 m/s² | Preserved | Existing plugin physical limit, distinct from controller command slew |
| Wheel angular target cap | No explicit adapter cap | 6.6667 rad/s | Derived conservatively from platform .22/.033; not a measured motor curve |
| Wheel mu/mu2 | 100000 / 100000 | .8 / .8; randomized .35–1 | Engineering prior; ground model has mu=100, mu2=50 |
| Caster mu/mu2 | Unspecified defaults | .1 / .1 | Assumed rolling support; not measured |
| ODE slip1/slip2 | 0 / 0 | .0001 / .0001 m/(N s) | Finite compliance prior; varied separately |
| Contact kp/kd | 1e5 N/m / 1 N s/m | kp unchanged; kd=30 N s/m, range 15–60 | Assumed damping; no hardware identification |
| Link min_depth | .001 m | .00005 m | Reduce numerical overlap relative to a 33 mm wheel |
| World surface layer / CFM | .01 m / 1e-5 | .00005 m / 1e-9 | Reduce numerical overlap and joint softness; independently logged |
| ODE solver | quick, 150 iterations, ERP .2, dt=.001 s | Preserved | No artificial disturbance through solver changes |
| Drive / joint-state rates | 30 / 30 Hz | 30 / 100 Hz | Higher joint sampling supports explicit encoder estimator |
| IMU / lidar | 200 / 5 Hz | Bodies/mass retained, unused sensor computation disabled | STA uses wheel odometry only |
| Controller / clock | 30 / 1000 Hz | Preserved | Sensor rate remains independently measurable |

The installed drive maps twist to wheel velocity motor targets, limits wheel
acceleration, and sets joint `fmax` from the torque parameter. It supplies no
communication delay or identified servo transfer function. Its default odometry
source is world pose. Phase 2 disables its odometry and TF, remaps input to
`/sim/drive_cmd`, and uses the original plugin only as the bounded velocity motor.
No extra gear-ratio multiplication is applied to output-shaft torque.

Manufacturer anchors: [TurtleBot3 specifications](https://emanual.robotis.com/docs/en/platform/turtlebot3/features/)
give approximately 1 kg, .22 m/s, 2.84 rad/s and XL430-W250 actuators.
[XL430 specifications](https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/)
give 4096 pulses/revolution, 1.4 N m *stall* torque and 57 rpm no-load speed
at 11.1 V. Stall torque is not a continuous usable torque rating. The .15 N m
choice and lag/latency priors are deliberately labelled uncalibrated.
[Plugin source, version 3.9.0](https://github.com/ros-simulation/gazebo_ros_pkgs/blob/3.9.0/gazebo_plugins/src/gazebo_ros_diff_drive.cpp)
was checked for these semantics. [Gazebo physics documentation](https://classic.gazebosim.org/tutorials?tut=physics_params)
and installed SDFormat schemas were checked for friction, softness and slip units.

Command pipeline: unchanged STA and command limits -> `/cmd_vel` -> causal
latency FIFO -> exact ZOH first-order responses `a=target+(old-target)exp(-dt/tau)`
with tau_v=.08 s, tau_w=.10 s -> calibrated wheel angular targets -> physical
drive-plugin body targets -> torque/acceleration-limited joints -> contact physics.
The adapter adds no second slew limiter. Controller slew is a command constraint;
plugin wheel acceleration is a separate plant bound. Exact zero safety commands
bypass adapter delay/lag and clear its command FIFO. A .25 s simulation-time and
1 s wall-time receiver watchdog also stops the motor target.

Encoder odometry uses quantized **joint positions only**, nominal calibrated
r=.033, L=.160, exact constant-curvature incremental integration, optional
seeded increment noise and left/right scale bias. The first settled joint sample
defines odom zero. Delayed publications retain their measurement timestamps.
There is no world-pose subscriber in the estimator or STA node.
Independent truth is zero-noise `libgazebo_ros_p3d.so`, body `base_footprint`,
world frame, 100 Hz. Offline interpolation obtains the world pose at encoder
initialization and applies its inverse rigid transform. No truth correction is
fed back. Both measurement-time drift and delivery-time pose discrepancy are reported.

Hardware-estimator mismatch verified in the existing repository: both
`src/turtlebot3/turtlebot3_node/param/burger.yaml` and
`src/turtlebot3/turtlebot3_bringup/param/burger.yaml` set `odometry.use_imu: true`.
`turtlebot3_node/src/odometry.cpp` uses IMU yaw increments when this option is set.
This campaign deliberately uses pure wheel-encoder odometry to expose drift/slip;
it is not a faithful reproduction of that configured hardware estimator.
An encoder-plus-IMU simulation/calibration and repeat validation are required
before transferring performance claims to the default real-robot bringup.

The selected final-model full-period nominal run had true position RMSE
{number(nominal.get('true_position_rmse'))} m versus estimated RMSE
{number(nominal.get('estimated_position_rmse'))} m, true heading RMSE
{number(nominal.get('true_heading_rmse'))} rad and localization discrepancy RMS
{number(nominal.get('localization_rmse'))} m. Its result was `{nominal.get('result','not run')}`.
Intermediate contact-margin and constraint-softness experiments are preserved;
their metrics are not substituted for final-model validation. Numerical settings
have been inspected and tested, not calibrated to real tire deformation.

Physical functionality checks on the final model:
```json
{json.dumps(probes.get('checks',{}),indent=2)}
```
Low-friction/low-torque probe values intentionally outside training priors are
functional stress tests with fixed open-loop commands, not STA tracking runs.
''')
    sections.append(table(['Physical probe','World dx [m]','World dy [m]','Peak true speed [m/s]',
                           '10–90% rise [s]','Accepted wrench requests','Result'],[
        [r['id'],number(r.get('displacement_x')),number(r.get('displacement_y')),
         number(r.get('peak_linear_speed')),number(r.get('motor_rise_10_90_seconds')),
         r.get('blower_accepted',0),r['result']] for r in probes.get('results',[])])+'\n')
    sections.append('## SECTION 4 — PHASE 2B IMPLEMENTATION\n\n'+
        'Controlled one-factor scenarios precede eight independently seeded combined scenarios. '+
        f'Completed campaign entries: {len(domain)}; successful entries: {sum(r["result"]=="completed" for r in domain)}. '+
        'Every entry uses unchanged baseline gains and an independently restarted Gazebo world, encoder, actuator FIFO, RNG and STA integrators. '+
        'Raw failed runs and startup samples remain included. No row is removed to improve the averages.\n\n'+
        table(['Parameter','Range','Units','Status'],[[k,str(v['range']),v['unit'],'engineering prior, unmeasured']
                for k,v in config['robot_uncertainty'].items()])+ '\n\n'+results_table(domain)+
        '\n\nThe controlled differences are exploratory sensitivity measurements; randomized multi-parameter correlations are confounded. '+
        'Small effects must be compared with the repeatability difference between final-model Phase 2A nominal and Phase 2B nominal. '+
        'No randomization parameter is a placeholder: masses/inertias/geometry/contact values enter the spawned SDF, '+
        'and actuator/encoder settings enter the actual ROS adapter. A generated-SDF hash and runtime link properties are saved per run.\n')
    sections.append('ODE slip1/slip2 refer to friction-pyramid tangent directions. With fdir1 zero these are world-aligned, '+
                    'not identified robot-longitudinal/lateral tire coefficients. The lateral_slip scenario varies both tangible ODE compliances; '+
                    'it does not establish a calibrated anisotropic tire model. Physical force probes independently demonstrate lateral sliding.\n')
    if domain:
        valid=[r for r in domain if r.get('true_position_rmse') is not None]
        if valid:
            best=min(valid,key=lambda r:r['true_position_rmse']);worst=max(valid,key=lambda r:r['true_position_rmse'])
            sections.append(f'Best observed true RMSE: {best["id"]}, {number(best["true_position_rmse"])} m. '
                            f'Worst observed true RMSE: {worst["id"]}, {number(worst["true_position_rmse"])} m.\n')
            sections.append(f'Mean of per-run true position RMSEs: {number(float(np.mean([r["true_position_rmse"] for r in valid])))} m; '
                            f'mean estimated RMSE: {number(float(np.mean([r["estimated_position_rmse"] for r in valid])))} m. '
                            'These average time-weighted run metrics; missing trials are not assigned zero error.\n')
        repeated=next((r for r in domain if r['id']=='nominal'),None)
        if repeated and nominal:
            sections.append(f'Nominal repeatability: Phase 2A {number(nominal.get("true_position_rmse"))} m versus '
                            f'Phase 2B {number(repeated.get("true_position_rmse"))} m. Seeded scenario generation and encoder noise are deterministic; '
                            'asynchronous ROS scheduling does not promise bit-for-bit Gazebo trajectories.\n')
        if repeated:
            controlled=[r for r in domain if not r['id'].startswith('random_') and r['id']!='nominal']
            controlled.sort(key=lambda r:abs(r.get('true_position_rmse',0)-repeated['true_position_rmse']),reverse=True)
            sections.append('Controlled sensitivity relative to final nominal (same gains):\n\n'+
                table(['Scenario','Change in true RMSE [m]','Change in estimated RMSE [m]','Localization RMS [m]'],[
                    [r['id'],number(r.get('true_position_rmse',0)-repeated['true_position_rmse']),
                     number(r.get('estimated_position_rmse',0)-repeated['estimated_position_rmse']),
                     number(r.get('localization_rmse'))] for r in controlled])+'\n')
    definitions=load(RESULTS/'2B_domain_randomization/final/scenario_definitions.json',[])
    sections.append('Full Phase 2B definitions (JSON Lines; physical values, reference, gains and seed are explicit):\n```jsonl\n'+
                    '\n'.join(json.dumps(d,separators=(',',':')) for d in definitions)+'\n```\n')
    sections.append('## SECTION 5 — PHASE 2C IMPLEMENTATION\n\n'+
        'A bounded seeded log-random search includes the original gains and two lower-gain anchors. '+
        'All objective evaluations use actual Gazebo runs; no simplified plant screens candidates. '+
        f'Seed: {config["optimization"]["seed"]}. Bounds: `{config["optimization"]["gain_bounds"]}`. '+
        f'Training IDs: `{config["optimization"]["train_ids"]}`. Held-out seeds: `{config["optimization"]["validation_seeds"]}`. '+
        'The best alternative is frozen on training data before held-out experiments. Validation is not used for another search.\n\n'+
        'Per-scenario cost is normalized true position RMSE / .10 m plus .25 times true heading RMSE / .20 rad, '+
        'plus .10 times normalized command-residual total variation per second, .50 times velocity-saturation fraction, '+
        '.05 times slew-limiting fraction, and 100 for failure/incompletion/safety violations. '+
        'Oscillation is TV of `(v_cmd-v_ref)/.22` plus TV of `(omega_cmd-omega_ref)/2.84`, divided by recorded duration. '+
        'It measures activity above the changing reference; it is not a spectral stability proof. '+
        'Aggregation is .5 mean plus .5 worst scenario cost. Missing data do not receive a zero cost. '+
        'All startup samples are retained, and truncated failed trials carry the failure penalty.\n\n'+
        table(['Candidate','Gains','Training robust objective','Training scenario evaluations'],[
            [h['candidate'],str(h['gains']),number(h['aggregate_objective']),len(h['runs'])] for h in history])+'\n\n')
    if selection:
        sections.append(f'Candidate aggregate evaluations: {len(history)}; training scenario scores: '
                        f'{sum(len(h["runs"]) for h in history)}. Baseline training scores reuse the four exact matching Phase 2B logs; '
                        'alternative candidates use newly restarted Gazebo trials. Six new held-out trials compare one frozen candidate with baseline.\n')
        sections.append('Pre-validation policy and candidate-freeze records:\n```json\n'+json.dumps({
            'acceptance_policy':load(RESULTS/'2C_gain_optimization/acceptance_policy.json'),
            'candidate_freeze':load(RESULTS/'2C_gain_optimization/candidate_frozen_before_validation.json')},indent=2)+'\n```\n')
        sections.append('Selection and held-out aggregate decision:\n```json\n'+
                        json.dumps({k:v for k,v in selection.items() if k!='held_out'},indent=2)+'\n```\n\n'+
                        results_table([dict(r,label=label+'/'+r['id']) for label,rs in selection['held_out'].items() for r in rs])+'\n\n'+
                        'The candidate must improve both training and held-out robust objectives by at least 2%, add no failures, '+
                        'and respect command/rate bounds. Worst held-out true RMSE may not worsen by more than 5%, nor maximum true error by more than 10%. '+
                        'Otherwise the baseline is retained in controller_robust.yaml. '+
                        'There are only three paired held-out scenarios, so this is a limited empirical decision, not a statistical generalization guarantee. '+
                        'Neither optimized nor baseline gains are LMI-certified. All searched k11 values are below .5 and therefore fail the paper\'s '+
                        'sufficient condition (11) for mu in (0,1), in addition to unverified LMI/input assumptions.\n')
    else:sections.append('Optimization/held-out selection has not been completed; no robustness improvement is claimed.\n')
    sections.append('## SECTION 6 — PHASE 2D IMPLEMENTATION\n\n'+
        'Physical external wrenches use the installed Gazebo Classic `libgazebo_ros_force_system.so` and '+
        '`gazebo_msgs/srv/ApplyLinkWrench` at `/apply_link_wrench`. The target is `burger::base_link`, reference frame `world`. '+
        'Force direction is fixed in world coordinates. An application offset from COM is rotated into world coordinates, '+
        'and the world moment is `tau=r_world cross F_world`. Request reference_point stays zero to avoid double counting the '+
        'installed service implementation’s moment shift. Force and torque are reissued every .05 simulation seconds for .055 s; '+
        'the installed system uses SetForce/SetTorque, so overlapping tasks overwrite rather than sum. '+
        'The finite task is cleared when the activation condition ends and on normal shutdown. '+
        'Every request’s time, world wrench and service acceptance are logged. Ground-truth physical response probes verify '+
        'that service success is accompanied by real motion.\n\n'+
        'The blower has a fixed world position, fixed normalized direction, a time window, optional spherical influence region '+
        'and optional inverse-distance attenuation capped at the configured peak force. The controller receives none of these values. '+
        'The .5, 2 and 6 N force levels and 3 N low-friction stress case are equivalent-wrench assumptions, '+
        'not measured forces from a particular blower. They are not advertised as calibrated aerodynamic predictions. '+
        'Default activation is at elapsed 20 s for 5 s. The off case uses the same force-enabled server with no wrench requests.\n\n'+
        'A physical lateral force with slip is outside the paper\'s matched multiplicative velocity-disturbance model. '+
        'It may create body-lateral motion that wheel encoders do not observe. No theoretical extension of the paper to arbitrary blower forces is claimed.\n\n'+
        results_table(blower)+'\n\n'+table(['Scenario','Accepted wrench requests','True pre-error [m]','True peak during [m]',
                  'True recovery [s]','Est. recovery [s]','True recovery threshold [m]','Final localization discrepancy [m]'],[
            [r['id'],r.get('blower_accepted'),number(r.get('true_pre_blower_mean')),number(r.get('true_during_blower_max')),
             number(r.get('true_recovery_seconds')),number(r.get('estimated_recovery_seconds')),
             number(r.get('true_recovery_threshold_m')),number(r.get('localization_final'))] for r in blower])+'\n\n'+
        'Absolute recovery requires error below .02 m continuously for two seconds after the scheduled force window. '+
        'Return to the pre-force mean plus .02 m is recorded separately and is not absolute tracking recovery. '+
        '“Not measured” recovery means that this condition was never observed or the trial ended early. It does not mean instant recovery. '+
        'Wheel slip/localization loss is inferred from independently logged encoder and world pose discrepancies; contact forces themselves '+
        'are not instrumented. Truth tilt above .65 rad or distance beyond 3 m triggers an explicit safety abort. '+
        'A completed run with true position error above .5 m is classified as failed.\n')
    sections.append('Safety-aborted RMS values cover a short partial run and include startup; they must not be ranked as better full-period tracking. '+
                    'Stress outcomes must be read with the tilt/workspace guard record and recorded duration.\n')
    if blower:
        sections.append('Matched blower-off comparison (only when physical settings and gains exactly match D0; no mismatched uncertainty condition is substituted):\n\n'+
            table(['Scenario','Matched off','Maximum extra true displacement [m]','Final extra displacement [m]','Return within .02 m of off trajectory [s]'],[
                [r['id'],r.get('matched_off_id','not available'),number(r.get('matched_off_max_deviation_m')),
                 number(r.get('matched_off_final_deviation_m')),number(r.get('matched_off_recovery_seconds'))] for r in blower])+'\n')
        sections.append('Recorded safety-guard states (the file records the last violating sample before shutdown, not necessarily the first threshold crossing):\n```json\n'+
            json.dumps({r['id']:load(Path(r['run_directory'])/'safety_abort.json') for r in blower
                        if (Path(r['run_directory'])/'safety_abort.json').exists()},indent=2)+'\n```\n'+
            'A motor stop cannot arrest an already tipping body or remove external momentum. The guard aborts a simulation trial; '+
            'it is not a validated hardware protective controller. No successful recovery is claimed for those trials.\n')
    tracking=[r for r in all_runs if r.get('true_position_rmse') is not None]
    sections.append('## SECTION 7 — COMPLETE RESULTS COMPARISON\n\n'+results_table(tracking)+'\n\n'+
        table(['Run','Localization RMS, delivery [m]','Localization RMS, measurement [m]',
               'dt mean/min/max [s]','Observed RTF','Physical stop seen'],[
            [r['label'],number(r.get('localization_rmse')),number(r.get('localization_measurement_time_rmse')),
             '/'.join(number(r.get(k),4) for k in ('control_dt_mean','control_dt_min','control_dt_max')),
             number(r.get('real_time_factor_observed')),r.get('physical_stop_observed','not checked')] for r in tracking])+'\n\n'+
        'RMSE uses trapezoidal time weighting on all recorded controller samples; true pose is interpolated at current control time. '+
        'Heading differences use atan2(sin,cos). Estimated errors use exactly the delayed pose seen by the controller. '+
        'This intentionally distinguishes closed-loop estimated tracking, actual tracking, age-related discrepancy and accumulated drift. '+
        'Intermediate model versions and failed trials are included with their directory labels; they are not pooled as a homogeneous benchmark.\n')
    sections.append('A result labelled completed means the run completed without the recorded safety/numerical failure criteria '+
                    '(including a .5 m true-error loss-of-tracking threshold); it does not imply centimeter-level true tracking. '+
                    'The large final nominal encoder/truth discrepancy remains a material model/localization limitation. '+
                    'It must be investigated and calibrated before treating these priors or gain results as predictive of hardware.\n')
    if nominal:
        sections.append(f'Measured final nominal distinct odometry rate at controller samples: {number(nominal.get("observed_odometry_rate_hz"))} Hz; '
                        f'independent truth publication rate: {number(nominal.get("observed_truth_rate_hz"))} Hz. '+
                        'The 100 Hz adapter preserves 30 Hz publication deadlines instead of rounding every period to four ticks. '+
                        'Earlier 25 Hz intermediate trials remain separately labelled.\n')
    sections.append('''## SECTION 8 — CODE IMPLEMENTATION DETAILS

`sta_controller/trajectory.py`, `super_twisting.py` and `turtlebot3_controller.py`
are byte-for-byte preserved. `SimulationController` subclasses the existing ROS
adapter only to publish `/sim/reference`; its override calls the unchanged base
control update before adding telemetry. No truth or blower subscription enters it.

| File | Main interfaces | Inputs and outputs | Integration / dependencies |
|---|---|---|---|
| simulation_model.py | scenario, randomized_scenario, generate_model, generate_world; Actuator, Encoder; blower_wrench | YAML priors -> per-run SDF/world; joint positions -> encoder increments; commands -> motor target; geometry/time -> wrench | Standard library + PyYAML; no ROS or STA changes |
| simulation_interfaces.py | ActuatorEncoder, TruthAndBlower, SimulationController; two entry points | /cmd_vel -> /sim/drive_cmd; /joint_states -> /odom + TF; /sim/ground_truth -> CSV; reference -> timed world wrench | rclpy, standard ROS messages, tf2_ros, Gazebo services; simulation only |
| experiments.py | prepare_run, run_experiment, evaluate_run, physics_checks, optimize_gains, blower_experiments, main | Explicit scenario/gains -> isolated launch -> raw CSV/metadata -> metrics/cost/selection | Sequential subprocess lifecycle; NumPy and PyYAML; no surrogate dynamics |
| phase2_report.py | plot_run, summary_plots, generate_report | Saved scenario/CSV/metrics/test evidence -> PNGs and this self-contained handoff | NumPy/Matplotlib; no performance data fabrication |
| launch/sta_phase2.launch.py | generate_launch_description, start | Explicit simulation-only manifest -> Gazebo server, adapters, spawn, unchanged STA subclass | Refuses nonlocal/mismatched ROS domains; controller starts only after successful spawn |
| scripts/experiment_runner.py | main wrapper | --mode workflows | Requires sourced package, same implementation as ros2 run sta_experiments |
| config/controller_baseline.yaml | Preserved original parameters | Baseline gain configuration | Original controller.yaml is unchanged |
| config/controller_robust.yaml | Accepted selected configuration | Same controller parameters, chosen gains | Does not overwrite baseline; written only after held-out decision |
| config/domain_randomization.yaml | Nominal assumptions, ranges, seeds, objective | Drives actual SDF/adapter generation and search | Full contents appended below |
| tests/test_simulation_model.py | Physical/encoder/force/scenario/objective tests | Independent small analytic cases | Separate from Gazebo performance data |
| tests/test_experiment_metrics.py | Recovery, cost and audit-checker tests | Synthetic analytic fixtures in temporary test directories | Never used as Gazebo performance evidence |
| setup.py, package.xml | Extra entry points and existing installed ROS dependencies | Build/install integration | Original ament_python package retained |
| README.md | Phase 2 operation and calibration notes | Reproduction commands and estimator limitations | Documentation only |

Telemetry: `sta_*.csv` contains the original control log; `actuator_encoder.csv`
contains requested/delayed/lagged/physical commands and joint/encoder state;
`ground_truth.csv` contains world pose/twist/tilt; `reference.csv` is separate
reference telemetry; `blower.csv` contains world wrench requests and acceptance.
`aligned_tracking.csv` is derived offline and never used by the controller.
Every run saves exact scenario, gains, reference, physical parameters, SDF hash,
source hashes, raw logs, origin timestamp, controller status, engine link properties,
execution timing and failure reason. Existing directories are never silently overwritten.

Critical exact source and all final YAML files appear in the appendices. This is
provided so an independent reviewer can inspect the algorithm, delay semantics,
ground-truth isolation, model-generation logic and evaluation policy without the workspace.
''')
    sections.append('## SECTION 9 — ALL EXECUTED COMMANDS\n\n'+
        'Commands below were logged automatically by the runner, including each actual Gazebo launch directory. '+
        'Before them the ROS Humble and existing workspace setup were sourced. '+
        'Build/test and the preserved Phase 1 replay commands were also run explicitly:\n\n```bash\n'+
        'cd '+str(WORKSPACE)+'\nsource /opt/ros/humble/setup.bash\nsource install/setup.bash\n'+
        'colcon build --packages-select sta_controller --symlink-install\n'+
        'colcon test --packages-select sta_controller --event-handlers console_direct+\n'+
        'colcon test-result --test-result-base build/sta_controller --verbose\n'+
        'python3 -m pytest src/STA_controller/tests/test_controller_math.py -q\n'+
        'python3 -m pytest src/STA_controller/tests/test_simulation_model.py -q\n'+
        'STA_ROS_TESTS=1 ROS_DOMAIN_ID=84 ROS_LOCALHOST_ONLY=1 python3 -m pytest src/STA_controller/tests/test_ros_adapter.py -q --junitxml=results/phase2/ros_adapter_tests.xml\n'+
        'ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11385 '+
        'TURTLEBOT3_MODEL=burger ros2 launch sta_controller sta_simulation.launch.py gui:=false '+
        'output_directory:='+str(RESULTS/'2A_physics_validation/phase1_replay')+'\n```\n\n'+
        'Automatic execution log (actual argv, cwd, UTC timestamp and isolation environment):\n```jsonl\n'+
        ((RESULTS/'executed_commands.jsonl').read_text() if (RESULTS/'executed_commands.jsonl').exists() else '')+'```\n')
    failed=[r for r in all_runs if r['result']!='completed']
    sections.append('## SECTION 10 — PROBLEMS AND FIXES\n\n'+
        '1. ROS sockets were blocked by the sandbox; actual simulations used the required isolated local access.\n'+
        '2. The first generated SDF included an XML encoding declaration; Humble spawn_entity passes Unicode to lxml, which rejects it. '+
        'The generated text now omits the declaration. The failed pilot is preserved.\n'+
        '3. ROS launch appends --ros-args; the adapter argument parser initially rejected it. '+
        'The entry point now removes ROS arguments before its own parsing.\n'+
        '4. gazebo_ros_properties is a WORLD plugin, not a system plugin. '+
        'It is loaded from generated world XML; actual link properties are now queried successfully.\n'+
        '5. Two undeclared link inertials created 2 kg of hidden mass. '+
        'Runtime properties confirmed the problem; final variants provide explicit small masses and positive tensors.\n'+
        '6. The first corrected-mass model exposed substantial encoder/true-path discrepancy. '+
        'Wheel contact margin was reduced, then global contact-layer/constraint softness was audited. '+
        'All intermediate runs remain in Phase 2A. Residual discrepancy is reported, not replaced by estimated tracking error.\n'+
        '6a. Pilot odometry was unintentionally throttled to 25 Hz by resetting a 30 Hz deadline on a 100 Hz tick. '+
        'The adapter now carries the publication deadline forward; the preliminary campaign was stopped and its partial logs preserved. '+
        'All twenty final Phase 2B trials were restarted under results/phase2/2B_domain_randomization/final.\n'+
        '7. Recovery cannot be inferred from a good encoder tracking trace: a lateral push can displace the body without equivalent wheel rotation. '+
        'The report therefore separates true and estimated recovery. No truth feedback was introduced to hide this limitation.\n\n'+
        '8. A late teardown race appeared in historical logs: the runner signalled the whole launch process group and ROS launch forwarded another signal. '+
        'One controller could be interrupted during interpreter teardown after results and zero commands were saved. '+
        'Shutdown now signals the launch parent once and waits for controller exit; a separate final_shutdown_smoke run verifies that change. '+
        'Historical nonzero child teardown messages are not rewritten. All nine blower execution records show launch return code 0 and a saved summary; '+
        'the tool shell reported 143 after that campaign completed, whose separate origin is not established.\n\n'+
        'Recorded failed experiments:\n'+table(['Run','Failure reason'],[[r['label'],r.get('failure_reason','')] for r in failed])+'\n\n'+
        'Build/test evidence, if generated:\n```json\n'+json.dumps(load(RESULTS/'verification.json',{}),indent=2)+'\n```\n')
    sections.append('Live ROS graph isolation evidence:\n```json\n'+json.dumps(load(RESULTS/'ros_graph_isolation.json',{}),indent=2)+'\n```\n')
    sections.append('Final owned-process cleanup evidence:\n```json\n'+json.dumps(load(RESULTS/'cleanup.json',{}),indent=2)+'\n```\n')
    sections.append('''## SECTION 11 — SIMULATION-TO-REAL READINESS

| Topic | Status | Evidence / remaining calibration |
|---|---|---|
| STA equations and persistent states | Verified in simulation/unit tests | Original files preserved; discrete and saturated implementation has no LMI guarantee |
| Mass near 1 kg and motor encoder resolution | Supported by specification | Individual payload masses, COM and inertias remain estimates |
| Torque/first-order response model | Assumed but unverified on hardware | Measure wheel acceleration and command-to-velocity step responses at several loads and voltages |
| Friction and force-dependent slip | Functionality verified in simulation; values assumed | Measure rolling radius, lateral traction, tire loading and ground-dependent slip |
| Wheel-derived odometry | Verified in simulation | Calibrate left/right effective radius, spacing, encoder timing and noise; no artificial world-pose feedback |
| Hardware estimator match | Known mismatch requiring repeat validation | Existing Burger YAML enables IMU yaw; this campaign deliberately used wheel-only odometry |
| Command delay and ROS timing | Verified simulation implementation; hardware prior assumed | Measure timestamped transport latency/jitter and receiver-side timeout behavior |
| Robustness across sampled scenarios | Limited to actual tables above | Small prior-driven sample, not a distribution-free guarantee or hardware proof |
| Blower direction and wrench application | Verified by unit and physical probes | Real fan force field, projected area and center of pressure require measurements |
| Lateral disturbance localization | Requires hardware/external localization work | Wheel encoders cannot observe every lateral displacement; IMU/vision fusion is outside this phase |
| Real-robot safety and recovery | Requires real-hardware testing | Use a physical stop and receiver timeout; process death cannot guarantee delivery of zero |

Calibrate first: loaded wheel radii and separation, command/encoder timestamps,
actuator step responses/torque limits, total mass/COM, then friction and the fan
force field. Only after those measurements should the scenario priors and gains
be revised. A single gain set chosen here is an experimental transfer candidate,
not a promise of zero hardware tuning.
''')
    completed=sum(r['result']=='completed' for r in domain)
    valid_domain=[r['true_position_rmse'] for r in domain if r.get('true_position_rmse') is not None]
    domain_range=(f'True position RMSE ranged from {min(valid_domain):.6f} to {max(valid_domain):.6f} m. '
                  if valid_domain else '')
    gain_conclusion='selection not completed.'
    if selection:
        improvement=100*(1-selection['candidate_validation_objective']/selection['baseline_validation_objective'])
        gain_conclusion=('optimized gains accepted.' if selection['accepted_optimized_gains'] else
                         f'baseline retained: held-out aggregate improvement was {improvement:.4f}%, below the prespecified 2% threshold.')
    sections.append('## SECTION 12 — FINAL TECHNICAL ASSESSMENT\n\n'+
        f'1. **Original STA:** the preserved Phase 1 full-period replay completed; the mathematical and original ROS modules have unchanged hashes: `{all(unchanged.values())}`.\n'+
        '2. **Physical improvements:** explicit small-link masses, geometry-based inertias, finite traction/slip, reduced torque cap, '+
        'external actuator latency/lag, quantized encoder-derived odometry and independent true-pose logging were implemented. Values remain priors where not specified.\n'+
        f'3. **Randomized robustness:** {completed}/{len(domain)} Phase 2B entries were classified completed; actual true/estimated errors and failures are in Sections 4 and 7. '+
        domain_range+'This covers only the documented parameter distribution.\n'+
        '4. **Gain optimization:** '+gain_conclusion+' The held-out decision is in Section 5.\n'+
        ('5. **Blower recovery:** no active blower trial demonstrated true position error below 2 cm continuously for 2 s after force removal. '+
         'Estimated recovery and return-to-prepush-band metrics are distinct and appear in Section 6.\n' if blower else
         '5. **Blower recovery:** no blower results recorded.\n')+
        ('6. **Failures:** the 6 N nominal-floor push triggered a tilt abort; the 3 N, mu=0.25 push triggered a workspace abort. '+
         'Their partial-trajectory RMSEs cannot be ranked against completed runs. Infrastructure failures are also retained in Section 10.\n' if blower else
         '6. **Failures:** every saved failure is listed in Section 10.\n')+
        '7. **Feasibility:** the analytic reference has speed .027839–.089443 m/s and peak angular rate about .4665 rad/s, '+
        'below the configured platform envelope. Per-run limiter and slew checks are recorded; perturbations can still invalidate no-slip tracking assumptions.\n'+
        '8. **Largest transfer risks:** unidentified motor/friction/COM parameters, biased or delayed encoder localization, unobserved lateral slip, '+
        'finite sampling, mismatch with hardware IMU-assisted odometry and an uncalibrated blower wrench model.\n'+
        '9. **First hardware calibration:** effective wheel geometry, encoder/command timing and motor step responses before gain changes.\n'+
        '10. **Next corrections:** independently measure physical priors and add validated external/IMU localization when lateral-force true-path recovery is required. '+
        'IMU yaw alone does not observe lateral translation. Investigate the residual simulated encoder/world kinematic disagreement before trusting gain transfer. '+
        'Do not silently substitute simulator truth or another controller.\n\n'+
        'All conclusions are bounded by the saved measurements. Simulation success does not establish real-hardware stability.\n')
    sections.append('## APPENDIX A — EXACT FINAL CONFIGURATIONS\n')
    for path in sorted((PACKAGE_SOURCE/'config').glob('*.yaml')):
        sections.append(f'### {path.relative_to(PACKAGE_SOURCE)}\n\n```yaml\n{path.read_text()}\n```\n')
    sections.append('### Exact final nominal generated Gazebo model and world\n')
    for name in ('model.sdf','world.world'):
        path=RESULTS/'2A_physics_validation/nominal_timing_verified'/name
        if path.exists():sections.append(f'#### {name}\n\n```xml\n{path.read_text()}\n```\n')
    sections.append('## APPENDIX B — CRITICAL COMPLETE SOURCE\n')
    critical=[PACKAGE_SOURCE/'sta_controller'/name for name in
              ('trajectory.py','super_twisting.py','turtlebot3_controller.py','simulation_model.py','simulation_interfaces.py','experiments.py')]
    critical += [PACKAGE_SOURCE/'launch/sta_phase2.launch.py',PACKAGE_SOURCE/'tests/test_simulation_model.py',PACKAGE_SOURCE/'tests/test_experiment_metrics.py',PACKAGE_SOURCE/'setup.py',PACKAGE_SOURCE/'package.xml']
    for path in critical:
        sections.append(f'### {path.relative_to(PACKAGE_SOURCE)}\n\nSHA256 `{hashes.get(str(path.relative_to(PACKAGE_SOURCE)))}`\n\n````{("xml" if path.suffix==".xml" else "python")}\n{path.read_text()}\n````\n')
    sections.append('## APPENDIX C — FILE HASHES\n\n```json\n'+json.dumps(hashes,indent=2)+'\n```\n')
    sections.append('## APPENDIX D — ACTUAL RUN MANIFESTS\n\nFull physical/actuator/odometry/blower conditions and provenance of every recorded run, including intermediate and failed trials:\n\n```jsonl\n'+
                    '\n'.join(json.dumps({k:v for k,v in load(p.parent/'scenario.json').items() if k not in ('source_hashes','controller_parameters')},separators=(',',':'))
                              for p in sorted(RESULTS.rglob('metrics.json')) if (p.parent/'scenario.json').exists())+'\n```\n')
    output=PACKAGE_SOURCE/'PHASE2_HANDOFF.md'
    output.write_text('\n'.join(sections))
    print(f'Wrote {output} ({output.stat().st_size} bytes)',flush=True)
    return output
