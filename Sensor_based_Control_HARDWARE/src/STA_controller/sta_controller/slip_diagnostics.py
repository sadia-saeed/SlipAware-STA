"""Read-only wheel/body slip observation and offline diagnostics; never feedback."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

from .experiments import read_csv, align_truth, dump


def intervals(times, candidate, minimum=.5):
    """Only continuous candidate runs, with no >100 ms gaps, qualify as sustained."""
    times=np.asarray(times);candidate=np.asarray(candidate,dtype=bool)
    mask=np.zeros(len(times),dtype=bool);events=[];start=None
    for i,yes in enumerate(candidate):
        if start is not None and (not yes or times[i]-times[i-1]>.1):
            end=i-1
            if times[end]-times[start]>=minimum:
                mask[start:end+1]=True;events.append({'start':float(times[start]),'end':float(times[end]),'duration':float(times[end]-times[start])})
            start=None
        if yes and start is None:start=i
    if start is not None and times[-1]-times[start]>=minimum:
        mask[start:]=True;events.append({'start':float(times[start]),'end':float(times[-1]),'duration':float(times[-1]-times[start])})
    return mask,events


def classify(times,wheel,forward,planar,thresholds):
    moving=np.abs(wheel)>=thresholds['wheel_speed_threshold']
    stalled=moving & (np.asarray(planar)<=thresholds['true_speed_threshold'])
    deficit=moving & (np.sign(wheel)*(np.asarray(wheel)-np.asarray(forward))>=thresholds['speed_deficit_threshold'])
    stall,stall_events=intervals(times,stalled,thresholds['min_duration'])
    mismatch,mismatch_events=intervals(times,deficit,thresholds['min_duration'])
    return stall,mismatch,stall_events,mismatch_events


def force_at(times,directory):
    """Accepted, scheduled wrench coverage, truncated by acknowledged clear events."""
    result=np.zeros((len(times),3));force=read_csv(Path(directory)/'blower.csv')
    clears=[];events=Path(directory)/'blower_events.jsonl'
    if events.exists():
        for line in events.read_text().splitlines():
            e=json.loads(line)
            if e['event']=='clear_completed' and e.get('success'):clears.append(e['sim_time'])
    if force is not None:
        for row in force:
            if not row['accepted']:continue
            start=row['start_time'];end=start+row['duration']
            end=min([end]+[t for t in clears if t>=start])
            inside=(times>=start)&(times<end)
            result[inside]=[row['fx_world'],row['fy_world'],row['fz_world']]
    return result


def export_slip(directory):
    directory=Path(directory);meta=json.loads((directory/'scenario.json').read_text())
    original=read_csv(next(directory.glob('sta_*.csv')));truth=read_csv(directory/'ground_truth.csv')
    joints=read_csv(directory/'wheel_joint_states.csv')
    if original is None or truth is None or joints is None or len(original)<2:
        dump(directory/'metrics.json',{'status':'insufficient diagnostic samples','complete_force_interval':False});return
    d=original;t=d['sim_time'];elapsed=d['elapsed'];origin=json.loads((directory/'encoder_origin.json').read_text())['sim_time']
    x,y,theta,_=align_truth(truth,origin,t)
    heading=np.interp(t,truth['sim_time'],np.unwrap(truth['theta_world']))
    vx=np.interp(t,truth['sim_time'],truth['vx_world']);vy=np.interp(t,truth['sim_time'],truth['vy_world'])
    forward=vx*np.cos(heading)+vy*np.sin(heading);planar=np.hypot(vx,vy)
    left=np.interp(t,joints['sim_time'],joints['left_velocity_rad_s']);right=np.interp(t,joints['sim_time'],joints['right_velocity_rad_s'])
    wheel=.033*(left+right)/2
    thresholds=meta['slip_diagnostics'];stall,mismatch,stall_events,mismatch_events=classify(t,wheel,forward,planar,thresholds)
    force=force_at(t,directory);magnitude=np.linalg.norm(force,axis=1);on=magnitude>0
    true_error=np.hypot(d['xd']-x,d['yd']-y);odom_error=np.hypot(d['xd']-d['x'],d['yd']-d['y']);local=np.hypot(d['x']-x,d['y']-y)
    mx,my,_,_=align_truth(truth,origin,d['odom_stamp'])
    measurement_local=np.hypot(d['x']-mx,d['y']-my)
    fields=['sim_time','elapsed','reference_elapsed','x_desired','y_desired','theta_desired','x_odom','y_odom','theta_odom','v_odom',
        'x_true','y_true','theta_true','v_true','true_planar_speed','left_velocity_rad_s','right_velocity_rad_s',
        'wheel_forward_velocity','v_cmd','omega_cmd','force_n','force_on','tracking_error_true','tracking_error_odom',
        'localization_error','wheel_velocity_vs_true_velocity','sustained_stall','sustained_speed_deficit','controller_mode','safety_failure']
    status=json.loads(next(directory.glob('sta_*.status.json')).read_text());guard=directory/'safety_abort.json'
    failure=(json.loads(guard.read_text())['reason'] if guard.exists() else status.get('fault',''))
    mode='moving_capture' if meta['controller_parameters']['rejoin_on_pose_deviation'] else 'sta'
    data=np.column_stack([t,elapsed,d['reference_elapsed'],d['xd'],d['yd'],d['theta_d'],d['x'],d['y'],d['theta'],d['v_measured'],
        x,y,theta,forward,planar,left,right,wheel,d['v_cmd'],d['omega_cmd'],magnitude,on,true_error,odom_error,local,wheel-forward,stall,mismatch])
    with (directory/'tracking.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(fields+['odom_measurement_stamp','odom_age','localization_error_at_measurement_time'])
        for i,row in enumerate(data):writer.writerow([*row,mode,failure,d['odom_stamp'][i],d['odom_age'][i],measurement_local[i]])
    indices=[0,1,13,14,15,16,17,18,20,21,24,25,26,27]
    np.savetxt(directory/'wheel_slip.csv',data[:,indices],delimiter=',',comments='',header=','.join(fields[i] for i in indices))
    b=meta['physical']['blower'];start=b['start'];end=start+b['duration']
    def rms(values,mask):
        tt=t[mask];vv=values[mask]
        return float(np.sqrt(np.trapz(vv*vv,tt)/(tt[-1]-tt[0]))) if len(tt)>1 and tt[-1]>tt[0] else None
    metrics={'thresholds':thresholds,'controller_mode':mode,'force_enabled':b['enabled'],'requested_force_n':b['force'],
        'force_window_s':[start,end],'force_basis':meta.get('blower_model',{}).get('force_basis'),
        'controller_completed':status['completed'],'controller_fault':status.get('fault',''),'safety_failure':failure,
        'full_force_window_observed':bool(elapsed[0]<=start and elapsed[-1]>=end),
        'reference_advanced_during_force':bool(np.all(np.diff(d['reference_elapsed'][on])>0)) if np.sum(on)>1 else None,
        'reference_paused_samples_during_force':int(np.sum(np.diff(d['reference_elapsed'][on])<=0)) if np.sum(on)>1 else 0,
        'stall_intervals':stall_events,'speed_deficit_intervals':mismatch_events,
        'stall_detected':bool(stall_events),'wheel_body_mismatch_detected':bool(mismatch_events),
        'accepted_wrench_requests':0 if read_csv(directory/'blower.csv') is None else int(np.sum(read_csv(directory/'blower.csv')['accepted'])),
        'maximum_localization_error_m':float(np.max(local)),
        'joint_velocity_source':'Gazebo JointState.velocity (rad/s), not commanded wheel targets; linearly interpolated offline to controller timestamps',
        'truth_is_feedback':False,'phases':{}}
    for name,mask in [('before',elapsed<start),('during',(elapsed>=start)&(elapsed<end)),('after',elapsed>=end)]:
        metrics['phases'][name]={'samples':int(np.sum(mask)),'true_tracking_rmse_m':rms(true_error,mask),
            'odom_tracking_rmse_m':rms(odom_error,mask),'localization_rmse_m':rms(local,mask),
            'measurement_time_localization_rmse_m':rms(measurement_local,mask),
            'mean_wheel_forward_m_s':float(np.mean(wheel[mask])) if np.any(mask) else None,
            'mean_true_forward_m_s':float(np.mean(forward[mask])) if np.any(mask) else None}
    epoch=json.loads((directory/'reference_epoch.json').read_text())['sim_time'];requests=read_csv(directory/'blower.csv')
    accepted=[] if requests is None else [r for r in requests if r['accepted']]
    for event in stall_events+mismatch_events:
        event.update(start_tracking_seconds=event['start']-epoch,end_tracking_seconds=event['end']-epoch)
    metrics['accepted_force_start_s']=min((float(r['start_time']-epoch) for r in accepted),default=None)
    metrics['last_scheduled_force_end_s']=max((float(r['start_time']+r['duration']-epoch) for r in accepted),default=None)
    events_file=directory/'blower_events.jsonl'
    events=[json.loads(line) for line in events_file.read_text().splitlines()] if events_file.exists() else []
    metrics['force_clear_ack_logged']=any(e['event']=='clear_completed' and e.get('success') for e in events) if b['enabled'] else None
    metrics['force_application_verified']=metrics['accepted_wrench_requests']>0 if b['enabled'] and b['force']>0 else None
    metrics['outcome']='safety_or_controller_failure' if failure else 'force_application_unverified' if metrics['force_application_verified'] is False else 'sustained_stationary_wheel_spin' if stall_events else 'wheel_body_speed_mismatch' if mismatch_events else 'no_sustained_slip_detected'
    dump(directory/'metrics.json',metrics)
    dump(directory/'experiment_status.json',{'controller':status,'safety_abort':json.loads(guard.read_text()) if guard.exists() else None,
        'execution':json.loads((directory/'execution.json').read_text()),'diagnostic_outcome':metrics['outcome']})
    (directory/'configuration.yaml').write_text(yaml.safe_dump(meta,sort_keys=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,7));ax.plot(d['xd'],d['yd'],'--',color='black',label='Desired reference')
    ax.plot(x,y,color='blue',label='Gazebo actual (truth)');ax.plot(d['x'],d['y'],color='red',label='Wheel/IMU odometry estimate')
    ax.plot(np.where(on,x,np.nan),np.where(on,y,np.nan),color='orange',linewidth=3,label='Actual while accepted force ON')
    ax.set(xlabel='x [m]',ylabel='y [m]',title=f'Wheel-slip diagnostic: {mode} | {metrics["outcome"]}');ax.axis('equal');ax.grid();ax.legend();fig.tight_layout();fig.savefig(directory/'trajectory_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));ax.plot(elapsed,wheel,label='Actual wheel-derived forward speed');ax.plot(elapsed,forward,label='True body-forward speed');ax.plot(elapsed,d['v_cmd'],label='Controller command')
    if b['enabled']:ax.axvspan(start,min(end,elapsed[-1]),color='orange',alpha=.15,label='Requested force window')
    for i,event in enumerate(mismatch_events):ax.axvspan(event['start']-epoch,event['end']-epoch,color='red',alpha=.2,label='Sustained wheel/body mismatch' if i==0 else None)
    title=(f'Prescribed {b["force"]:g} N, requested [{start:g}, {end:g}) s' if b['enabled'] else 'Blower disabled: matched baseline')
    title+='\n'+(f'Guard/fault: recording ends at {elapsed[-1]:.3f} s; ' if failure else '')+'negative true speed is backdrive, not stationary spin'
    ax.set(xlabel='Tracking time [s]',ylabel='Speed [m/s]',title=title);ax.grid();ax.legend();fig.tight_layout();fig.savefig(directory/'velocity_comparison.png',dpi=150);plt.close(fig)
    return metrics


class SlipObserver:
    """Extra read-only subscriptions on the existing truth logger, never a controller."""
    def __init__(self,node,metadata,output,frame):
        from sensor_msgs.msg import JointState
        from nav_msgs.msg import Odometry,Path as RosPath
        from geometry_msgs.msg import Twist
        from visualization_msgs.msg import MarkerArray
        from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy,qos_profile_sensor_data
        self.node,self.meta,self.output,self.frame=node,metadata,Path(output),frame
        self.closed=False;self.odom=None;self.wheels=None;self.command=(0.,0.);self.last_publish=-1e9
        self.last_state=None;self.candidate_start={'stall':None,'deficit':None}
        self.file=(self.output/'wheel_joint_states.csv').open('x',newline='');self.writer=csv.writer(self.file)
        self.writer.writerow(['sim_time','left_position_rad','right_position_rad','left_velocity_rad_s','right_velocity_rad_s'])
        node.create_subscription(JointState,'/joint_states',self.joints,qos_profile_sensor_data)
        node.create_subscription(Odometry,'/odom',self.odometry,qos_profile_sensor_data)
        node.create_subscription(Twist,'/cmd_vel',self.cmd,10)
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
        self.markers=node.create_publisher(MarkerArray,'/sim/wheel_slip_markers',qos)
        self.path_pub=node.create_publisher(RosPath,'/sim/truth_path_blower_on',qos);self.path=RosPath();self.path.header.frame_id='odom'

    def joints(self,msg):
        if self.closed:return
        if len(msg.velocity)!=len(msg.name) or len(msg.position)!=len(msg.name):return
        names=dict(zip(msg.name,range(len(msg.name))))
        if not {'wheel_left_joint','wheel_right_joint'}<=names.keys():return
        l,r=names['wheel_left_joint'],names['wheel_right_joint'];t=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        values=[t,msg.position[l],msg.position[r],msg.velocity[l],msg.velocity[r]]
        if not all(math.isfinite(v) for v in values):return
        self.wheels=(t,msg.velocity[l],msg.velocity[r]);self.writer.writerow(values);self.file.flush()

    def odometry(self,msg):
        if not self.closed:self.odom=msg

    def cmd(self,msg):
        if not self.closed:self.command=(msg.linear.x,msg.angular.z)

    def update(self,msg,epoch,force,accepted):
        if self.closed or self.odom is None or self.wheels is None or self.frame.origin is None:return
        from geometry_msgs.msg import PoseStamped,Point
        from visualization_msgs.msg import Marker,MarkerArray
        t=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if t-self.last_publish<.1:return
        self.last_publish=t;q=msg.pose.pose.orientation;p=msg.pose.pose.position
        xyz,quat=self.frame.pose((p.x,p.y,p.z),(q.x,q.y,q.z,q.w))
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        vx,vy=msg.twist.twist.linear.x,msg.twist.twist.linear.y
        true=vx*math.cos(yaw)+vy*math.sin(yaw);wheel=.033*(self.wheels[1]+self.wheels[2])/2
        odom=self.odom.pose.pose.position;gap=math.hypot(xyz[0]-odom.x,xyz[1]-odom.y)
        b=self.meta['physical']['blower'];elapsed=t-epoch if epoch is not None else -1
        on=bool(accepted and any(force) and b['enabled'] and b['start']<=elapsed<b['start']+b['duration'])
        limits=self.meta['slip_diagnostics'];fresh=abs(t-self.wheels[0])<.15
        candidates={'stall':fresh and abs(wheel)>=limits['wheel_speed_threshold'] and math.hypot(vx,vy)<=limits['true_speed_threshold'],
            'deficit':fresh and abs(wheel)>=limits['wheel_speed_threshold'] and math.copysign(1.,wheel)*(wheel-true)>=limits['speed_deficit_threshold']}
        confirmed={}
        for name,value in candidates.items():
            self.candidate_start[name]=(self.candidate_start[name] if self.candidate_start[name] is not None else t) if value else None
            confirmed[name]=self.candidate_start[name] is not None and t-self.candidate_start[name]>=limits['min_duration']
        text=Marker();text.header.frame_id='odom';text.header.stamp=msg.header.stamp;text.ns='wheel_slip';text.id=0
        text.type=Marker.TEXT_VIEW_FACING;text.action=Marker.ADD;text.pose.orientation.w=1.;text.pose.position.x=.1;text.pose.position.y=2.1;text.pose.position.z=.2;text.scale.z=.045
        text.color.r,text.color.g,text.color.b,text.color.a=(1.,.3,.3,1.) if confirmed['deficit'] else (.85,.95,1.,1.)
        text.text=(f'WHEEL / BODY DIAGNOSTIC | {"FORCE ON" if on else "FORCE OFF"}\nWheel {wheel:.3f} | true forward {true:.3f} | command {self.command[0]:.3f} m/s\n'
                   f'Localization gap {gap:.3f} m | STALL {confirmed["stall"]} | MISMATCH {confirmed["deficit"]}\nWhite: desired | Blue: actual | Red: odometry | Orange: force ON')
        link=Marker();link.header=text.header;link.ns='wheel_slip';link.id=1;link.type=Marker.LINE_LIST;link.action=Marker.ADD;link.pose.orientation.w=1.;link.scale.x=.015
        link.color.r,link.color.b,link.color.a=1.,1.,1.;link.points=[Point(x=xyz[0],y=xyz[1],z=.12),Point(x=odom.x,y=odom.y,z=.12)]
        self.markers.publish(MarkerArray(markers=[text,link]));self.last_state=text;self.last_link=link
        if on:
            point=PoseStamped();point.header=text.header;point.pose.position.x,point.pose.position.y,point.pose.position.z=xyz
            point.pose.orientation.x,point.pose.orientation.y,point.pose.orientation.z,point.pose.orientation.w=quat
            self.path.header.stamp=msg.header.stamp;self.path.poses.append(point);self.path_pub.publish(self.path)

    def confirmed_clear(self):
        if self.closed and self.last_state is not None:
            from visualization_msgs.msg import MarkerArray
            self.last_state.text=self.last_state.text.replace('FORCE ON','FORCE CLEARED | TRIAL ENDED').replace('FORCE OFF','FORCE CLEARED | TRIAL ENDED')
            self.markers.publish(MarkerArray(markers=[self.last_state,self.last_link]))

    def close(self):
        if not self.closed:
            self.file.close();self.closed=True;self.path_pub.publish(self.path)
