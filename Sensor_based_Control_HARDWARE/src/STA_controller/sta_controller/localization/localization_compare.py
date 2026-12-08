"""Bounded Gazebo observer and offline comparison. Truth never feeds localization."""
import argparse
import csv
import json
import math
import shutil
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path as RosPath
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64
from .lidar_odometry import seconds, angle


def interpolate(rows, times, columns):
    a = np.asarray(rows,float)
    order = np.argsort(a[:,0]); a = a[order]
    _, ids = np.unique(a[:,0],return_index=True);a=a[ids]
    result=[]
    for col in columns:
        v = np.unwrap(a[:,col]) if col == 3 else a[:,col]
        result.append(np.interp(times,a[:,0],v))
    return np.column_stack(result)


def export(output, data, epoch, failure, diagnostics):
    """One fixed truth-to-odom alignment at encoder zero, strictly evaluation-only."""
    output=Path(output)
    metadata=json.loads((output/'scenario.json').read_text())
    metrics={'mode':metadata['localization']['mode'],'failure':failure or None,
             'rf2o':metadata['localization']['rf2o'],'diagnostics':diagnostics,
             'gains':metadata['gains'],'controller_odom_topic':metadata['controller_parameters']['odom_topic'],
             'force':metadata['physical']['blower'],'epoch':epoch,
             'truth_alignment':'fixed at encoder origin; offline only'}
    for key,rows in data.items():
        if key in ('wheel','lidar','fused','truth','reference'):
            with (output/(key+'_poses.csv')).open('w',newline='') as f:
                writer=csv.writer(f);writer.writerow(['sim_time','x','y','yaw','v','vy','omega']);writer.writerows(rows)
    fused_mode=metadata['localization']['mode']=='fused'
    required=['wheel','lidar','truth','reference']+(['fused'] if fused_mode else [])
    if epoch is None or any(len(data[key])<3 for key in required):
        metrics.update(success=False,failure=failure or 'insufficient timestamped telemetry')
        (output/'metrics.json').write_text(json.dumps(metrics,indent=2));save_final_artifacts(output,metrics);return metrics
    origin=json.loads((output/'encoder_origin.json').read_text())['sim_time']
    base=interpolate(data['truth'],[origin],[1,2,3])[0]
    truth=np.asarray(data['truth'],float).copy()
    dx,dy=truth[:,1]-base[0],truth[:,2]-base[1];c,s=math.cos(base[2]),math.sin(base[2])
    truth[:,1]=c*dx+s*dy;truth[:,2]=-s*dx+c*dy;truth[:,3]-=base[2]
    lo=max(epoch,*[data[key][0][0] for key in required])
    hi=min(data['reference'][-1][0],*[data[key][-1][0] for key in required])
    ref=np.asarray(data['reference'],float);ref=ref[(ref[:,0]>=lo)&(ref[:,0]<=hi)]
    if len(ref)<3:
        metrics.update(success=False,failure=failure or 'no shared tracking interval')
        (output/'metrics.json').write_text(json.dumps(metrics,indent=2));save_final_artifacts(output,metrics);return metrics
    times=ref[:,0]; elapsed=times-epoch
    wheel=interpolate(data['wheel'],times,[1,2,3,4,5,6])
    lidar=interpolate(data['lidar'],times,[1,2,3,4,5,6])
    actual=interpolate(truth,times,[1,2,3,4,5,6])
    fused=interpolate(data['fused'],times,[1,2,3,4,5,6]) if fused_mode else None
    errors=np.column_stack([np.linalg.norm(wheel[:,:2]-actual[:,:2],axis=1),
                           np.linalg.norm(lidar[:,:2]-actual[:,:2],axis=1),
                           np.linalg.norm(ref[:,1:3]-actual[:,:2],axis=1)])
    blower=metadata['physical']['blower'];start=blower['start'];end=start+blower['duration']
    enabled=blower['enabled']; active=(elapsed>=start)&(elapsed<end)&enabled
    names=['wheel_localization_rmse_m','lidar_localization_rmse_m','true_tracking_rmse_m']
    if fused_mode:
        errors=np.column_stack([errors,np.linalg.norm(fused[:,:2]-actual[:,:2],axis=1)])
        names.append('fused_localization_rmse_m')
    def stats(mask):
        if not np.any(mask):return {'samples':0}
        return {'samples':int(mask.sum()),**dict(zip(names,np.sqrt(np.mean(errors[mask]**2,axis=0)).tolist())),
                'max_true_tracking_error_m':float(errors[mask,2].max())}
    metrics.update(overall=stats(np.ones(len(times),bool)),
        phases={'before':stats(elapsed<start),'during':stats((elapsed>=start)&(elapsed<end)) if enabled else {'samples':0},
                'after':stats(elapsed>=end) if enabled else {'samples':0}},
        observed_tracking_seconds=float(elapsed[-1]),
        full_force_window_observed=bool(not enabled or elapsed[-1]>=end),
        wheel_max_localization_error_m=float(errors[:,0].max()),
        lidar_max_localization_error_m=float(errors[:,1].max()))
    for key in ('scan','wheel','lidar'):
        stamps=np.array([row[0] for row in data[key]])
        dt=np.diff(stamps);dt=dt[dt>0]
        metrics[key+'_rate_hz']=float(1/np.median(dt)) if len(dt) else None
        metrics[key+'_max_gap_s']=float(dt.max()) if len(dt) else None
    accepted=[]
    forcefile=output/'blower.csv'
    if forcefile.exists():
        with forcefile.open() as f: force=list(csv.DictReader(f))
        accepted=[r for r in force if r.get('accepted') in ('1','1.0','True')]
        metrics['force_requests_accepted']=len(accepted)
        if accepted:
            metrics['first_force_tracking_s']=float(accepted[0]['start_time'])-epoch
            metrics['last_force_end_tracking_s']=float(accepted[-1]['start_time'])+float(accepted[-1]['duration'])-epoch
    # Audit accepted physical wrench intervals against the controller epoch.
    # Requested metadata alone cannot establish that the experiment matched.
    metrics['force_protocol_valid']=not enabled
    if enabled:
        intervals=sorted((float(r['start_time'])-epoch,float(r['start_time'])+float(r['duration'])-epoch) for r in accepted)
        merged=[]
        for left,right in intervals:
            if merged and left<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],right)
            else:merged.append([left,right])
        covered=sum(max(0.,min(right,end)-max(left,start)) for left,right in merged)
        metrics['accepted_force_intervals_tracking_s']=merged
        metrics['force_window_coverage_seconds']=covered
        metrics['force_protocol_valid']=bool(intervals and abs(intervals[0][0]-start)<.15 and
            abs(max(right for left,right in intervals)-end)<.15 and covered>=blower['duration']-.15)
        if not metrics['force_protocol_valid']:
            metrics['failure']=failure or 'Accepted wrench intervals do not match tracking seconds 2–12'
    statuses=list(output.glob('sta_*.status.json'))
    status=json.loads(statuses[-1].read_text()) if statuses else {}
    period=metadata['duration'];full=metadata['localization'].get('full_trajectory',False)
    completed=bool(status.get('completed') and status.get('phase')=='complete' and status.get('reference_elapsed',0)>=period-.05)
    metrics.update(full_trajectory_requested=full,full_period_completion=completed,controller_status=status,
        configured_reference_period_s=period,reference_elapsed_s=status.get('reference_elapsed'),
        final_position_error_m=float(errors[-1,2]),maximum_true_tracking_error_m=float(errors[:,2].max()),
        localization_failure_count=sum((output/n).exists() for n in ('lidar_fault.json','localization_fault.json')),
        safety_stop_events=[n for n in ('safety_abort.json','interface_fault.json','localization_fault.json') if (output/n).exists()])
    if full and not completed:metrics['failure']=metrics['failure'] or 'Original controller did not complete the full reference'
    metrics['success']=not metrics['failure'] and metrics['full_force_window_observed'] and metrics['force_protocol_valid'] and (not full or completed)
    cfg=metadata['localization']['settings'].get('fusion',{})
    tolerance=cfg.get('recovery_tolerance',.05);confirm=cfg.get('recovery_confirmation',1.)
    deviation=bool(enabled and np.any(active) and errors[active,2].max()>tolerance)
    recovery=None;since=None
    for t,error in zip(elapsed,errors[:,2]):
        if t<end:continue
        if error<=tolerance:
            if since is None:since=t
            if t-since>=confirm and recovery is None:recovery=since-end
        else:since=None
    metrics['recovery']={'actual_deviation':deviation,'tolerance_m':tolerance,'confirmation_seconds':confirm,
        'seconds_after_force':recovery if deviation else None,
        'status':('no_significant_deviation' if not deviation else 'not_recovered' if recovery is None else
                  'recovered_and_within_tolerance_at_end' if since is not None and elapsed[-1]-since>=confirm else 'recovered_then_departed')}
    logs=list(output.glob('sta_*.csv'))
    metrics['finish_alignment_seconds']=status.get('recovery_paused_seconds',0.)
    metrics['overall_includes_finish_alignment']=True
    if logs:
        with logs[-1].open() as f:control=list(csv.DictReader(f))
        metrics['command_saturation_fraction']=sum(r['velocity_limited'] in ('1','1.0','True') for r in control)/max(1,len(control))
        forcing=[r for r in control if start<=float(r['elapsed'])<end] if enabled else []
        metrics['reference_advances_during_force']=all(float(b['reference_elapsed'])>float(a['reference_elapsed']) for a,b in zip(forcing,forcing[1:]))
        metrics['command_rate_limit_fraction']=sum(r['rate_limited'] in ('1','1.0','True') for r in control)/max(1,len(control))
    slipfile=output/'slip_diagnostics.csv';slip=[]
    if slipfile.exists():
        with slipfile.open() as f:slip=list(csv.DictReader(f))
        tracking_slip=[r for r in slip if float(r['stamp'])>=epoch]
        metrics['slip_active_samples']=sum(r['slip']=='True' for r in tracking_slip)
        metrics['slip_switches']=sum(a['slip']!=b['slip'] for a,b in zip(tracking_slip,tracking_slip[1:]))
        metrics['wheel_covariance_range']=[min(float(r['wheel_variance']) for r in slip),max(float(r['wheel_variance']) for r in slip)]

    rows=np.column_stack([times,elapsed,ref[:,1:4],wheel[:,:3],lidar[:,:3],actual[:,:3],active,errors[:,:3],
                          wheel[:,3],lidar[:,3],actual[:,3]])
    if fused_mode:rows=np.column_stack([rows,fused[:,:3],errors[:,3],fused[:,3]])
    header=['sim_time','tracking_time','desired_x','desired_y','desired_yaw','wheel_x','wheel_y','wheel_yaw',
            'lidar_x','lidar_y','lidar_yaw','truth_x','truth_y','truth_yaw','blower_on',
            'wheel_error_m','lidar_error_m','tracking_error_m','wheel_v','lidar_v','truth_v']
    if fused_mode:header+=['fused_x','fused_y','fused_yaw','fused_error_m','fused_v']
    if rows.shape[1]!=len(header):raise ValueError('CSV physical quantity/header mismatch')
    if not np.isfinite(rows).all():raise ValueError('Nonfinite localization CSV')
    with (output/'localization.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,6),facecolor='#24262b');ax.set_facecolor('#24262b')
    ax.plot(ref[:,1],ref[:,2],color='white',linestyle='--',label='Desired')
    if fused_mode:ax.plot(fused[:,0],fused[:,1],color='#2de065',label='Fused EKF estimate')
    ax.plot(actual[:,0],actual[:,1],color='#368bff',label='Gazebo actual')
    ax.scatter(actual[0,0],actual[0,1],marker='o',color='white',s=30,label='Start')
    ax.scatter(actual[-1,0],actual[-1,1],marker='x',color='white',s=45,label='End')
    if active.any():ax.scatter(actual[active,0],actual[active,1],s=7,c='orange',label='Blower ON')
    gains=', '.join(f'{k}={v:g}' for k,v in metadata['gains'].items())
    ax.set(xlabel='x [m]',ylabel='y [m]',title=f"True tracking RMSE {metrics['overall']['true_tracking_rmse_m']*1000:.1f} mm; final {metrics['final_position_error_m']*1000:.1f} mm\n{gains}")
    ax.tick_params(colors='white');ax.xaxis.label.set_color('white');ax.yaxis.label.set_color('white');ax.title.set_color('white')
    for spine in ax.spines.values():spine.set_color('white')
    ax.axis('equal');ax.grid(True,alpha=.25);ax.legend();fig.tight_layout();fig.savefig(output/'trajectory_comparison.png',dpi=150,facecolor=fig.get_facecolor());plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True)
    for values,label in [(wheel,'Wheel/IMU'),(lidar,'LiDAR'),(actual,'Truth')]:axes[0].plot(elapsed,values[:,3],label=label)
    for index,label in enumerate(['Wheel localization','LiDAR localization','True tracking']):axes[1].plot(elapsed,errors[:,index],label=label)
    for ax in axes:
        if enabled:ax.axvspan(start,end,color='orange',alpha=.15,label='Blower ON')
        ax.grid(True);ax.legend()
    axes[0].set_ylabel('Base forward velocity [m/s]');axes[1].set(xlabel='Tracking time [s]',ylabel='Error [m]')
    fig.tight_layout();fig.savefig(output/'velocity_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for i,label in enumerate(['Wheel localization','LiDAR localization','True tracking']+(['Fused localization'] if fused_mode else [])):
        ax.plot(elapsed,errors[:,i],label=label)
    if enabled:ax.axvspan(start,end,color='orange',alpha=.15,label='Blower ON')
    ax.set(xlabel='Tracking time [s]',ylabel='Error [m]');ax.grid(True);ax.legend();fig.tight_layout();fig.savefig(output/'localization_errors.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(8,5),sharex=True)
    for values,label in [(wheel,'Wheel'),(lidar,'LiDAR'),(actual,'Truth')]:axes[0].plot(elapsed,values[:,3],label=label)
    if slip:axes[1].step([float(r['stamp'])-epoch for r in slip],[int(r['slip']=='True') for r in slip],where='post',label='Detected slip')
    for ax in axes:
        if enabled:ax.axvspan(start,end,color='orange',alpha=.15,label='Blower ON')
        ax.grid(True);ax.legend()
    axes[0].set_ylabel('Forward velocity [m/s]');axes[1].set(xlabel='Tracking time [s]',ylabel='Slip status',xlim=(0,float(elapsed[-1])))
    fig.tight_layout();fig.savefig(output/'velocity_slip.png',dpi=150);plt.close(fig)
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    save_final_artifacts(output,metrics)
    return metrics


class Comparison(Node):
    def __init__(self, output, duration):
        super().__init__('sta_localization_compare',parameter_overrides=[rclpy.parameter.Parameter('use_sim_time',value=True)])
        self.output=Path(output);self.duration=duration
        self.data={key:[] for key in ('wheel','lidar','fused','truth','reference','scan','command')}
        self.metadata=json.loads((self.output/'scenario.json').read_text());self.full=duration==0
        self.epoch=None;self.finished=False;self.failure='';self.stop_started=None
        self.started=time.monotonic();self.ready=False;self.diagnostics={}
        self.paths={key:RosPath() for key in ('wheel','lidar')}
        self.path_pub={key:self.create_publisher(RosPath,f'/localization/{key}_path',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)) for key in self.paths}
        for key,topic in [('wheel','/odom'),('lidar','/localization/lidar_odom'),('fused','/localization/fused_odom'),('truth','/sim/ground_truth'),('reference','/sim/reference')]:
            self.create_subscription(Odometry,topic,lambda msg,k=key:self.pose(k,msg),qos_profile_sensor_data)
        self.create_subscription(LaserScan,'/scan',self.scan,qos_profile_sensor_data)
        self.create_subscription(Twist,'/cmd_vel',self.command,10)
        self.create_subscription(Float64,'/sim/reference_epoch',self.reference_epoch,
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(.05,self.tick)

    def pose(self,key,msg):
        p=msg.pose.pose.position;t=seconds(msg.header.stamp)
        try: theta=angle(msg.pose.pose.orientation)
        except ValueError:return
        if not all(math.isfinite(v) for v in (p.x,p.y,theta)):return
        v=msg.twist.twist.linear.x;vy=msg.twist.twist.linear.y
        if key=='truth':v,vy=math.cos(theta)*v+math.sin(theta)*vy,-math.sin(theta)*v+math.cos(theta)*vy
        self.data[key].append((t,p.x,p.y,theta,v,vy,msg.twist.twist.angular.z))
        if key in self.paths and len(self.data[key])%3==0:
            path=self.paths[key];path.header=msg.header
            point=PoseStamped();point.header=msg.header;point.pose=msg.pose.pose;path.poses.append(point)
            self.path_pub[key].publish(path)

    def scan(self,msg):
        self.data['scan'].append((seconds(msg.header.stamp),sum(math.isfinite(r) for r in msg.ranges),len(msg.ranges)))

    def command(self,msg):
        self.data['command'].append((self.get_clock().now().nanoseconds*1e-9,msg.linear.x,msg.angular.z))

    def reference_epoch(self,msg):self.epoch=msg.data

    def tick(self):
        now=self.get_clock().now().nanoseconds*1e-9
        if self.epoch is not None and 'controller_subscriptions' not in self.diagnostics:
            self.diagnostics['controller_subscriptions']={topic:[s.node_name for s in self.get_subscriptions_info_by_topic(topic)] for topic in ('/odom','/localization/lidar_odom','/localization/fused_odom')}
        if self.stop_started is None:
            for name in ('localization_fault.json','lidar_fault.json','safety_abort.json','interface_fault.json'):
                if (self.output/name).exists():
                    self.failure=name+': '+(self.output/name).read_text();break
            statuses=list(self.output.glob('sta_*.status.json'))
            normal_complete=False
            if statuses:
                state=json.loads(statuses[0].read_text())
                normal_complete=self.full and state.get('completed') and state.get('phase')=='complete'
                if not normal_complete:self.failure=self.failure or 'Controller ended unexpectedly: '+statuses[0].read_text()
            if time.monotonic()-self.started>max(150,90+3*self.metadata['duration']):
                self.failure=self.failure or 'Bounded experiment wall timeout'
            if self.epoch is None and time.monotonic()-self.started>90:
                self.failure=self.failure or 'No tracking epoch within startup allowance'
            if self.failure or normal_complete or (not self.full and self.epoch is not None and now-self.epoch>=self.duration):
                (self.output/'inspection_request.json').write_text(json.dumps({'reason':self.failure or 'bounded localization observation complete'}))
                self.stop_started=time.monotonic()
        if self.stop_started is not None:
            if (self.output/'inspection_ready.json').exists() or time.monotonic()-self.stop_started>6:
                self.diagnostics['force_clear_confirmed']=(self.output/'inspection_ready.json').exists()
                if not self.diagnostics['force_clear_confirmed']:self.failure=self.failure or 'Stop/force-clear acknowledgment missing'
                commands=self.data['command'];self.diagnostics['last_command']=commands[-1][1:] if commands else None
                for topic,kind in [('/scan','sensor_msgs/msg/LaserScan'),('/localization/lidar_odom','nav_msgs/msg/Odometry')]:
                    self.diagnostics[topic]={'expected_type':kind,'publishers':[(p.node_name,p.topic_type) for p in self.get_publishers_info_by_topic(topic)]}
                self.finished=True


def main(args=None):
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--duration',type=float,required=True)
    opts,ros_args=parser.parse_known_args(args);rclpy.init(args=ros_args)
    node=Comparison(opts.output,opts.duration)
    try:
        while rclpy.ok() and not node.finished:rclpy.spin_once(node,timeout_sec=.1)
    except KeyboardInterrupt:
        node.failure=node.failure or 'Interrupted'
    finally:
        metrics=export(node.output,node.data,node.epoch,node.failure,node.diagnostics)
        print(json.dumps({key:metrics.get(key) for key in ('mode','success','failure','overall','phases')}),flush=True)
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


def save_final_artifacts(output,metrics):
    """Keep completion, measured tracking, localization and recovery separate."""
    output=Path(output);overall=metrics.get('overall',{});status=metrics.get('controller_status',{})
    tracking={k:metrics.get(k) for k in ('final_position_error_m','maximum_true_tracking_error_m','command_saturation_fraction','command_rate_limit_fraction','recovery')}
    tracking.update(measurement_source='Gazebo truth, offline only',true_tracking_rmse_m=overall.get('true_tracking_rmse_m'),
        phases={k:{n:v for n,v in values.items() if 'tracking' in n or n=='samples'} for k,values in metrics.get('phases',{}).items()})
    localization={'measurement_source':'Gazebo truth, offline only','units':'m',
        'overall':{k:v for k,v in overall.items() if 'localization' in k},
        'phases':{k:{n:v for n,v in values.items() if 'localization' in n or n=='samples'} for k,values in metrics.get('phases',{}).items()},
        'failure_count':metrics.get('localization_failure_count',0)}
    sustained=metrics.get('recovery',{}).get('status')=='recovered_and_within_tolerance_at_end'
    tolerance=metrics.get('recovery',{}).get('tolerance_m',.05)
    experiment={'reference_completed':metrics.get('full_period_completion',False),
        'controller_reported_success':bool(status.get('completed')),'protocol_completed':metrics.get('success',False),
        'physical_tracking_within_tolerance_at_end':metrics.get('final_position_error_m',float('inf'))<=tolerance,
        'sustained_recovery':sustained,'recovery_status':metrics.get('recovery',{}).get('status'),
        'zero_command_sent':status.get('zero_command_sent',False),'fault':metrics.get('failure'),
        'safety_stop_events':metrics.get('safety_stop_events',[]),'hardware_validated':False}
    for name,value in [('tracking_metrics.json',tracking),('localization_metrics.json',localization),('experiment_status.json',experiment)]:
        (output/name).write_text(json.dumps(value,indent=2,allow_nan=False))
    logs=list(output.glob('sta_*.csv'))
    if logs:shutil.copyfile(logs[-1],output/'tracking.csv')
    elif not (output/'tracking.csv').exists():(output/'tracking.csv').write_text('sim_time,x,y\n')
    if not (output/'localization.csv').exists():(output/'localization.csv').write_text('sim_time,fused_x,fused_y\n')


def reference_marker(path):
    """RViz Path has no dashed style; use the existing Marker LINE_LIST type."""
    from visualization_msgs.msg import Marker
    from geometry_msgs.msg import Point
    marker=Marker();marker.header=path.header;marker.ns='desired_reference';marker.id=0
    marker.type=Marker.LINE_LIST;marker.action=Marker.ADD;marker.pose.orientation.w=1.
    marker.scale.x=.004;marker.color.r=marker.color.g=marker.color.b=marker.color.a=1.
    distance=0.
    for a,b in zip(path.poses,path.poses[1:]):
        p,q=a.pose.position,b.pose.position;ds=math.hypot(q.x-p.x,q.y-p.y)
        if ds>0 and distance%.04<.025:
            marker.points.extend([Point(x=p.x,y=p.y,z=.025),Point(x=q.x,y=q.y,z=.025)])
        distance+=ds
    return marker


def attach_desired_display(node):
    from visualization_msgs.msg import Marker
    node.desired_marker_pub=node.create_publisher(Marker,'/localization/desired_dashed',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.desired_marker_sub=node.create_subscription(RosPath,'/sta_controller/desired_path',
        lambda msg:node.desired_marker_pub.publish(reference_marker(msg)),QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))


def export_hardware_results(directory,params):
    """Hardware trajectory is an estimate; never invent true localization errors."""
    directory=Path(directory);path=directory/'tracking.csv'
    if not path.exists():return
    with path.open() as f:rows=list(csv.DictReader(f))
    if not rows:return
    columns={k:np.array([float(r[k]) for r in rows]) for k in ('sim_time','x','y','theta','xd','yd','theta_d','v_measured','omega_measured','odom_age')}
    error=np.hypot(columns['x']-columns['xd'],columns['y']-columns['yd']);rmse=float(np.sqrt(np.mean(error**2)))
    metrics={'measurement_source':'fused estimated trajectory; no independent ground truth','estimated_tracking_rmse_m':rmse,
        'estimated_final_position_error_m':float(error[-1]),'samples':len(rows),'true_tracking_rmse_m':None}
    (directory/'tracking_metrics.json').write_text(json.dumps(metrics,indent=2))
    (directory/'localization_metrics.json').write_text(json.dumps({'accuracy_measured':False,'ground_truth_available':False,
        'source':'/localization/fused_odom','max_odom_age_s':float(columns['odom_age'].max()),'localization_rmse_m':None},indent=2))
    with (directory/'localization.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['time_s','fused_x_m','fused_y_m','fused_yaw_rad','forward_velocity_m_s','yaw_rate_rad_s'])
        writer.writerows(zip(*(columns[k] for k in ('sim_time','x','y','theta','v_measured','omega_measured'))))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,6),facecolor='#24262b');ax.set_facecolor('#24262b')
    ax.plot(columns['xd'],columns['yd'],'--',color='white',label='Desired')
    ax.plot(columns['x'],columns['y'],color='#2de065',label='Fused estimated trajectory')
    gains=', '.join(f'{k}={params[k]:g}' for k in ('k11','k12','k21','k22'))
    ax.set(title=f'ESTIMATED tracking RMSE {rmse*1000:.1f} mm; estimated final {error[-1]*1000:.1f} mm\n{gains}',xlabel='x [m]',ylabel='y [m]')
    ax.tick_params(colors='white');ax.xaxis.label.set_color('white');ax.yaxis.label.set_color('white');ax.title.set_color('white')
    ax.axis('equal');ax.grid(True,alpha=.25);ax.legend();fig.tight_layout();fig.savefig(directory/'trajectory_comparison.png',dpi=150,facecolor=fig.get_facecolor());plt.close(fig)
