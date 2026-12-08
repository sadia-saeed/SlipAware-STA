"""Validated robot_localization inputs and guarded output. No EKF or truth access."""
import argparse
from collections import deque
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from nav_msgs.msg import Odometry, Path as RosPath
from geometry_msgs.msg import PoseStamped
from robot_localization.srv import SetPose
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from .lidar_odometry import seconds, angle, wrap
from .slip_detector import SlipDetector
import yaml


def covariance(diagonal):
    out=[0.]*36
    for i,value in enumerate(diagonal):out[7*i]=float(value)
    return out


def rotation(q):
    a=np.array([q.x,q.y,q.z,q.w],float);n=np.linalg.norm(a)
    if not np.isfinite(a).all() or abs(n-1)>.05:raise ValueError('invalid quaternion')
    x,y,z,w=a/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def scan_quality(msg,cfg):
    r=np.asarray(msg.ranges,float);valid=np.isfinite(r)&(r>=msg.range_min)&(r<=msg.range_max)
    if not len(r) or valid.sum()<40 or valid.mean()<cfg['min_scan_fraction']:return 0.
    a=msg.angle_min+np.arange(len(r))*msg.angle_increment
    points=np.column_stack([r[valid]*np.cos(a[valid]),r[valid]*np.sin(a[valid])])
    eig=np.linalg.eigvalsh(np.cov(points.T))
    ratio=float(eig[0]/max(eig[-1],1e-12))
    return float(min(1.,valid.mean()/cfg['min_scan_fraction'],ratio/cfg['min_geometry_ratio']))


def mean_angular_rate(samples,start,end,edge_tolerance=.05):
    """Integrate stamped gyro samples over the same interval as two LiDAR poses."""
    if end<=start or len(samples)<2:return None
    rows=np.asarray(samples,float)
    if (not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0) or
            rows[0,0]>start+edge_tolerance or rows[-1,0]<end-edge_tolerance):return None
    times=np.r_[start,rows[(rows[:,0]>start)&(rows[:,0]<end),0],end]
    if np.max(np.diff(times))>.100001:return None
    return float(np.trapz(np.interp(times,rows[:,0],rows[:,1]),times)/(end-start))


def hardware_configuration(cfg):
    cfg=deepcopy(cfg);hardware=cfg.pop('hardware',{})
    for key in ('lidar_timeout','min_scan_fraction'):
        if key in hardware:cfg['fusion'][key]=hardware.pop(key)
    cfg.update(hardware)
    return cfg


class SensorAdapter(Node):
    def __init__(self,cfg,output,use_sim_time=True):
        super().__init__('sta_sensor_adapter',parameter_overrides=[rclpy.parameter.Parameter('use_sim_time',value=use_sim_time)])
        self.cfg,self.f,self.output=cfg,cfg['fusion'],Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.detector=SlipDetector(self.f);self.failed=False;self.ready=False
        self.fault_reason='';self.last_lidar_rejection='';self.scan_reason='Waiting for a valid LiDAR scan'
        self.times={};self.receipts={};self.quality=0.;self.anchor=None;self.imu_offset=None
        self.initialized=False;self.initial_pose=None;self.initial_future=None
        self.initial_client=self.create_client(SetPose,'/set_pose')
        self.wheels=deque(maxlen=500);self.lidars=deque(maxlen=100);self.gyros=deque(maxlen=500)
        self.gyro=0.;self.lidar_velocity=0.;self.lidar_lateral_velocity=0.;self.lidar_distance=0.;self.wheel_velocity=0.;self.last_raw=None
        self.buffer=Buffer();self.listener=TransformListener(self.buffer,self)
        self.wheel_pub=self.create_publisher(Odometry,'/localization/ekf_wheel',10)
        self.lidar_pub=self.create_publisher(Odometry,'/localization/ekf_lidar',10)
        self.imu_pub=self.create_publisher(Imu,'/localization/ekf_imu',50)
        self.fused_pub=self.create_publisher(Odometry,cfg['fused_odom_topic'],10)
        self.fused_path=RosPath();self.fused_count=0
        self.fused_path_pub=self.create_publisher(RosPath,'/localization/fused_path',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        from .localization_compare import attach_desired_display
        attach_desired_display(self)
        self.status_pub=self.create_publisher(String,'/localization/slip_status',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry,cfg['wheel_odom_topic'],self.wheel,qos_profile_sensor_data)
        self.create_subscription(Odometry,cfg['odom_topic'],self.lidar,qos_profile_sensor_data)
        self.create_subscription(Imu,cfg['imu_topic'],self.imu,qos_profile_sensor_data)
        self.create_subscription(LaserScan,cfg['scan_topic'],self.scan,qos_profile_sensor_data)
        self.create_subscription(Odometry,'/localization/ekf_raw',self.fused,10)
        self.file=(self.output/'slip_diagnostics.csv').open('x',newline='',buffering=1)
        self.writer=csv.writer(self.file);self.writer.writerow(['stamp','slip','confidence','wheel_v','lidar_v','residual','wheel_variance','scan_quality','healthy'])
        self.inputs=(self.output/'fusion_inputs.csv').open('x',newline='',buffering=1)
        self.input_writer=csv.writer(self.inputs);self.input_writer.writerow(['source','stamp','x','y','yaw','v','gyro_z','variance'])
        with (self.output/'lidar_rejections.csv').open('x',newline='') as file:
            csv.writer(file).writerow(['stamp','reason','lidar_rate','imu_interval_rate','latest_imu_rate'])
        self.create_timer(.05,self.watchdog)
        self.create_timer(.1,self.wall_watchdog,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def now(self):return self.get_clock().now().nanoseconds*1e-9

    def valid_time(self,key,stamp):
        now=self.now()
        if not math.isfinite(stamp) or stamp>now+.05 or now-stamp>self.f['sensor_timeout']:return False
        old=self.times.get(key)
        if old is not None and stamp<old:
            self.fail(key+' timestamp moved backwards');return False
        if old is not None and stamp==old:return False
        return True

    def received(self,key,stamp):
        self.times[key]=stamp;self.receipts[key]=time.monotonic()

    def fresh(self,key,limit=None):
        if limit is None:
            limit=self.f.get('lidar_timeout',self.f['sensor_timeout']) if key in ('lidar','scan') else self.f['sensor_timeout']
        return key in self.times and -.05<=self.now()-self.times[key]<=limit and time.monotonic()-self.receipts[key]<1.

    def fail(self,reason):
        if self.failed:return
        self.failed=True;self.fault_reason=reason
        (self.output/'localization_fault.json').write_text(json.dumps({'stamp':self.now(),'reason':reason}))
        self.get_logger().error('Localization STOP (latched): '+reason)
        msg=Odometry();msg.header.stamp=self.get_clock().now().to_msg()
        msg.header.frame_id= self.cfg['odom_frame'];msg.child_frame_id=self.cfg['base_frame'];msg.pose.pose.position.x=float('nan')
        self.fused_pub.publish(msg);self.publish_status(reason)

    def wheel(self,msg):
        if self.failed:return
        stamp=seconds(msg.header.stamp);v=msg.twist.twist.linear.x
        if (not self.valid_time('wheel',stamp) or not math.isfinite(v) or abs(v)>1. or
            msg.header.frame_id!=self.cfg['odom_frame'] or msg.child_frame_id!=self.cfg['base_frame']):return
        if self.anchor is None:
            if abs(v)>.01 or not all(math.isfinite(x) for x in (msg.pose.pose.position.x,msg.pose.pose.position.y)):return
            try:self.anchor=angle(msg.pose.pose.orientation)
            except ValueError:return
            self.initial_pose=deepcopy(msg)
        driver_variance=float(msg.twist.covariance[0])
        if not math.isfinite(driver_variance) or driver_variance<0:return
        self.received('wheel',stamp);self.wheels.append((stamp,v))
        out=deepcopy(msg);out.pose.covariance=covariance([1e6]*6)
        out.twist.twist.linear.y=0.  # Rolling kinematic constraint, not another pose measurement.
        lateral_variance=self.f['wheel_slip_stddev']**2 if self.detector.slip else self.f['lateral_stddev']**2
        out.twist.covariance=covariance([max(self.detector.wheel_variance(),driver_variance),lateral_variance,1e6,1e6,1e6,1e6])
        # Config enables vx and the rolling vy=0 constraint; no wheel pose/yaw is reused.
        self.initialize_pose()
        if self.initialized:self.wheel_pub.publish(out)
        self.input_writer.writerow(['wheel',stamp,'','','',v,'',out.twist.covariance[0]])

    def imu(self,msg):
        if self.failed or self.anchor is None:return
        stamp=seconds(msg.header.stamp)
        if not self.valid_time('imu',stamp) or msg.orientation_covariance[0]<0 or msg.angular_velocity_covariance[0]<0:return
        if not all(math.isfinite(v) for v in list(msg.orientation_covariance)+list(msg.angular_velocity_covariance)):return
        if any(c[i]<0 for c in (msg.orientation_covariance,msg.angular_velocity_covariance) for i in (0,4,8)):return
        try:
            if msg.header.frame_id==self.cfg['base_frame']:r=np.eye(3)
            else:r=rotation(self.buffer.lookup_transform(self.cfg['base_frame'],msg.header.frame_id,rclpy.time.Time()).transform.rotation)
            world_body=rotation(msg.orientation)@r.T
            yaw=math.atan2(world_body[1,0],world_body[0,0])
            gyro=r@np.array([msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z])
            if not np.isfinite(gyro).all() or abs(gyro[2])>self.f['max_lidar_yaw_rate']:return
        except Exception:return  # TF/invalid samples cannot refresh sensor health.
        if self.imu_offset is None:self.imu_offset=wrap(self.anchor-yaw)
        yaw=wrap(yaw+self.imu_offset);self.gyro=float(gyro[2]);self.received('imu',stamp)
        self.gyros.append((stamp,self.gyro))
        out=Imu();out.header=deepcopy(msg.header);out.header.frame_id=self.cfg['base_frame']
        out.orientation.z,out.orientation.w=math.sin(yaw/2),math.cos(yaw/2)
        out.angular_velocity.x,out.angular_velocity.y,out.angular_velocity.z=map(float,gyro)
        orientation_cov=r@np.asarray(msg.orientation_covariance).reshape(3,3)@r.T
        gyro_cov=r@np.asarray(msg.angular_velocity_covariance).reshape(3,3)@r.T
        yc=max(self.f['imu_yaw_stddev']**2,float(orientation_cov[2,2]))
        gc=max(self.f['imu_gyro_stddev']**2,float(gyro_cov[2,2]))
        if not all(math.isfinite(x) and x>0 for x in (yc,gc)):return
        out.orientation_covariance=[yc,0.,0.,0.,yc,0.,0.,0.,yc]
        out.angular_velocity_covariance=[gc,0.,0.,0.,gc,0.,0.,0.,gc]
        out.linear_acceleration_covariance[0]=-1.
        if self.initialized:self.imu_pub.publish(out)
        self.input_writer.writerow(['imu',stamp,'','',yaw,'',self.gyro,yc])

    def scan(self,msg):
        if self.failed:return
        stamp=seconds(msg.header.stamp)
        if not self.valid_time('scan',stamp):return
        self.quality=scan_quality(msg,self.f)
        if self.quality>=1.:
            self.received('scan',stamp);self.scan_reason=''
        else:
            ranges=np.asarray(msg.ranges,float)
            valid=int(np.sum(np.isfinite(ranges)&(ranges>=msg.range_min)&(ranges<=msg.range_max)))
            fraction=valid/max(1,len(ranges))
            if valid<40 or fraction<self.f['min_scan_fraction']:
                self.scan_reason=f'LiDAR coverage {valid}/{len(ranges)} ({fraction:.1%}); require >=40 beams and {self.f["min_scan_fraction"]:.0%}'
            else:self.scan_reason='LiDAR scene geometry insufficient for localization'

    def lidar(self,msg):
        if self.failed:return
        stamp=seconds(msg.header.stamp)
        if not self.valid_time('lidar',stamp) or self.quality<1. or not self.fresh('scan'):return
        try:
            p=msg.pose.pose.position;pose=(stamp,p.x,p.y,angle(msg.pose.pose.orientation))
            if not all(math.isfinite(x) for x in pose):return
            if msg.header.frame_id!=self.cfg['odom_frame'] or msg.child_frame_id!=self.cfg['base_frame']:return
            if self.lidars:
                previous=self.lidars[-1];dt=stamp-previous[0]
                rate=wrap(pose[3]-previous[3])/dt
                interval_rate=mean_angular_rate(self.gyros,previous[0],stamp)
                # Until a complete history is available, retain the previous
                # conservative instantaneous check. Never increase its tolerance.
                compared_rate=self.gyro if interval_rate is None else interval_rate
                if self.fresh('imu') and abs(rate-compared_rate)>self.f['lidar_imu_rate_tolerance']:
                    self.last_lidar_rejection='LiDAR/IMU angular disagreement'
                    with (self.output/'lidar_rejections.csv').open('a',newline='') as file:
                        csv.writer(file).writerow([stamp,self.last_lidar_rejection,rate,compared_rate,self.gyro])
                    return
                if (math.hypot(pose[1]-previous[1],pose[2]-previous[2])/dt>self.f['max_lidar_speed'] or
                    abs(wrap(pose[3]-previous[3]))/dt>self.f['max_lidar_yaw_rate']):
                    self.last_lidar_rejection='LiDAR pose jump exceeds physical bounds'
                    return
        except (ValueError,ZeroDivisionError):return
        if self.lidars:
            self.lidar_distance+=math.hypot(pose[1]-self.lidars[-1][1],pose[2]-self.lidars[-1][2])
        self.received('lidar',stamp);self.lidars.append(pose)
        self.last_lidar_rejection=''
        out=deepcopy(msg);s=self.f['lidar_position_stddev']**2+(self.f['lidar_drift_per_meter']*self.lidar_distance)**2
        out.pose.covariance=covariance([s,s,1e6,1e6,1e6,1e6]);out.twist.covariance=covariance([1e6]*6)
        if self.initialized:self.lidar_pub.publish(out)
        self.input_writer.writerow(['lidar',stamp,p.x,p.y,pose[3],'','',s])
        candidates=[row for row in self.lidars if row[0]<=stamp-self.f['slip_window']]
        if candidates and len(self.wheels)>2 and self.fresh('imu'):
            start=candidates[-1];dt=stamp-start[0]
            wheel=np.asarray(self.wheels);a=start[3]+wrap(pose[3]-start[3])/2
            self.lidar_velocity=(math.cos(a)*(pose[1]-start[1])+math.sin(a)*(pose[2]-start[2]))/dt
            self.lidar_lateral_velocity=(-math.sin(a)*(pose[1]-start[1])+math.cos(a)*(pose[2]-start[2]))/dt
            if wheel[0,0]<=start[0] and wheel[-1,0]>=stamp-.08:
                ts=np.r_[start[0],wheel[(wheel[:,0]>start[0])&(wheel[:,0]<stamp),0],stamp]
                self.wheel_velocity=float(np.trapz(np.interp(ts,wheel[:,0],wheel[:,1]),ts)/dt)
                self.detector.update(stamp,self.wheel_velocity,self.lidar_velocity,self.gyro,True,lateral_v=self.lidar_lateral_velocity)
        self.publish_status()

    def initialize_pose(self):
        """One acknowledged native EKF initialization, never a tracking-time reset."""
        if self.initialized or self.failed or self.initial_pose is None:return
        if self.initial_future is None:
            if not self.initial_client.service_is_ready():return
            request=SetPose.Request();request.pose.header=deepcopy(self.initial_pose.header)
            request.pose.pose.pose=deepcopy(self.initial_pose.pose.pose)
            # Local odom origin coordinates are defined, not a world-position fix.
            # The positive floor covers timestamp/initial frame alignment only.
            request.pose.pose.covariance=covariance([1e-6,1e-6,1e6,1e6,1e6,self.f['imu_yaw_stddev']**2])
            self.initial_future=self.initial_client.call_async(request)
        elif self.initial_future.done():
            if self.initial_future.exception() is not None or self.initial_future.result() is None:
                self.fail('Native EKF initial-pose acknowledgment failed');return
            self.initialized=True
            (self.output/'ekf_initial_pose.json').write_text(json.dumps({
                'stamp':seconds(self.initial_pose.header.stamp),'frame':self.initial_pose.header.frame_id,
                'x':self.initial_pose.pose.pose.position.x,'y':self.initial_pose.pose.pose.position.y,
                'yaw':self.anchor,'source':'one stationary native odometry pose; never updated during tracking'}))

    def healthy(self):
        return not self.failed and all(self.fresh(key) for key in ('wheel','imu','lidar','scan'))

    def fused(self,msg):
        if self.failed or not self.initialized or (self.output/'inspection_request.json').exists() or not self.healthy():return
        stamp=seconds(msg.header.stamp)
        if not self.valid_time('ekf',stamp):return
        try:
            p=msg.pose.pose.position
            values=(p.x,p.y,angle(msg.pose.pose.orientation),msg.twist.twist.linear.x,msg.twist.twist.angular.z)
            if not all(math.isfinite(v) for v in values):raise ValueError('nonfinite EKF state')
            if msg.header.frame_id!=self.cfg['odom_frame'] or msg.child_frame_id!=self.cfg['base_frame']:raise ValueError('EKF frame mismatch')
            cov=np.asarray(msg.pose.covariance).reshape(6,6)
            if not np.isfinite(cov).all() or cov[0,0]<=0 or cov[1,1]<=0 or max(cov[0,0],cov[1,1])>.25:raise ValueError('EKF position uncertainty invalid/excessive')
        except ValueError as error:self.fail(str(error));return
        self.received('ekf',stamp);self.last_raw=msg
        self.fused_pub.publish(msg)
        self.fused_count+=1
        if self.fused_count%3==0:
            pose=PoseStamped();pose.header=msg.header;pose.pose=msg.pose.pose
            self.fused_path.header=msg.header;self.fused_path.poses.append(pose)
            if len(self.fused_path.poses)>10000:del self.fused_path.poses[0]
            self.fused_path_pub.publish(self.fused_path)
        if not self.ready:
            self.ready=True;(self.output/'fused_ready.json').write_text(json.dumps({'stamp':stamp}))

    def publish_status(self,reason=''):
        if not reason and not self.failed and not self.healthy():
            missing=[key for key in ('wheel','imu','lidar','scan') if not self.fresh(key)]
            reason='Waiting for valid '+', '.join(missing)
            if 'scan' in missing and self.scan_reason:reason+=': '+self.scan_reason
        data={'stamp':self.now(),'healthy':self.healthy(),'fault':self.failed,'reason':reason or self.fault_reason,
              'slip':self.detector.slip,'confidence':self.detector.confidence,
              'wheel_v':self.wheel_velocity,'lidar_v':self.lidar_velocity,
              'residual':self.detector.residual,'wheel_variance':self.detector.wheel_variance(),'scan_quality':self.quality}
        self.status_pub.publish(String(data=json.dumps(data,allow_nan=False)))
        self.writer.writerow([data[k] for k in ('stamp','slip','confidence','wheel_v','lidar_v','residual','wheel_variance','scan_quality','healthy')])

    def watchdog(self):
        if self.failed or (self.output/'inspection_request.json').exists():return
        if self.ready:
            if not self.fresh('wheel') or not self.fresh('imu'):self.fail('Wheel/IMU measurements stale or invalid')
            elif not self.fresh('lidar') or not self.fresh('scan'):
                age=self.now()-min(self.times.get('lidar',0),self.times.get('scan',0))
                if self.detector.slip or age>self.f['lidar_grace']:
                    detail=self.last_lidar_rejection or 'no recent valid LiDAR/scan measurement'
                    self.fail(f'LiDAR unreliable during slip or beyond bounded prediction allowance: {detail}; age={age:.3f}s')
            elif not self.fresh('ekf'):self.fail('EKF output stale')
        self.publish_status()

    def wall_watchdog(self):
        if (self.output/'inspection_request.json').exists():return
        if self.ready and not self.failed and any(time.monotonic()-self.receipts.get(key,0)>1. for key in ('wheel','imu','lidar','ekf')):
            self.fail('Sensor/EKF wall watchdog expired')

    def destroy_node(self):
        self.file.close();self.inputs.close();return super().destroy_node()


def attach_hardware_guard(node):
    """Used by the existing disarmed/armed hardware workflow; publishes no command."""
    node.localization_health=None;node.localization_health_wall=0.
    def status(msg):
        try:node.localization_health=json.loads(msg.data);node.localization_health_wall=time.monotonic()
        except (ValueError,TypeError):node.localization_health=None
    node.localization_subscription=node.create_subscription(String,'/localization/slip_status',status,
        QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))


def require_hardware_health(node):
    data=getattr(node,'localization_health',None)
    if (not data or data.get('fault') or not data.get('healthy') or
        time.monotonic()-node.localization_health_wall>.3 or
        abs(node.get_clock().now().nanoseconds*1e-9-data['stamp'])>.3):
        raise RuntimeError('Fused localization health unavailable/stale/faulted; motion remains blocked')


def main(args=None):
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True);parser.add_argument('--hardware',action='store_true')
    opts,ros_args=parser.parse_known_args(args);rclpy.init(args=ros_args)
    node=SensorAdapter(yaml.safe_load(Path(opts.config).read_text()),opts.output,not opts.hardware)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


def require_no_localization_publishers(discovery_seconds=1.5):
    """Reject overlapping hardware pipelines before creating any ROS process."""
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    context=Context();rclpy.init(args=[],context=context)
    node=Node('sta_localization_startup_check',context=context,start_parameter_services=False)
    executor=SingleThreadedExecutor(context=context);executor.add_node(node)
    try:
        deadline=time.monotonic()+discovery_seconds
        while time.monotonic()<deadline:executor.spin_once(timeout_sec=.05)
        topics=('/localization/fused_odom','/localization/lidar_odom',
                '/localization/rf2o_raw','/localization/ekf_raw')
        occupied=[topic for topic in topics if node.get_publishers_info_by_topic(topic)]
        if occupied:
            raise RuntimeError('STA localization is already running on '+', '.join(occupied)+
                '. Stop its Terminal 1 with Ctrl+C before starting another pipeline.')
    finally:
        executor.remove_node(node);executor.shutdown()
        node.destroy_node();rclpy.shutdown(context=context)


def hardware_launch_actions(context,cfg):
    """Sensor/EKF pipeline only. Uses native topics, measured TF and wall time."""
    from datetime import datetime,timezone
    from launch_ros.actions import Node as LaunchNode
    from launch.substitutions import LaunchConfiguration
    from ament_index_python.packages import get_package_share_directory
    def arg(k):return LaunchConfiguration(k).perform(context)
    require_no_localization_publishers()
    cfg=hardware_configuration(cfg)
    cfg.update(wheel_odom_topic=arg('wheel_topic'),imu_topic=arg('imu_topic'),scan_topic=arg('scan_topic'),
        base_frame=arg('base_frame'),odom_frame=arg('odom_frame'),scan_frame=arg('scan_frame'))
    output=Path(arg('output_dir') or str(Path.cwd()/'hardware_results'/('localization_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')))).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=False)
    config=output/'localization.yaml';config.write_text(yaml.safe_dump(cfg))
    share=Path(get_package_share_directory('sta_controller'));mode=arg('localization_mode')
    if mode!='fused':raise ValueError('Final hardware supports fused feedback only')
    rf=LaunchNode(package='rf2o_laser_odometry',executable='rf2o_laser_odometry_node',name='rf2o',output='log',
        parameters=[{'use_sim_time':False,'laser_scan_topic':cfg['rf2o_scan_topic'],'odom_topic':cfg['raw_odom_topic'],
        'base_frame_id':cfg['base_frame'],'odom_frame_id':'rf2o_odom','publish_tf':False,'init_pose_from_topic':'','freq':30.0}],
        arguments=['--ros-args','--log-level','error'])
    adapter=LaunchNode(package='sta_controller',executable='sta_lidar_odometry',output='screen',
        arguments=['--config',str(config),'--output',str(output),'--hardware'])
    actions=[rf,adapter]
    if mode=='fused':
        actions.extend([LaunchNode(package='robot_localization',executable='ekf_node',name='ekf_filter_node',output='log',
            parameters=[str(share/'config/ekf_localization.yaml'),{'use_sim_time':False,'base_link_frame':cfg['base_frame'],
                        'odom_frame':cfg['odom_frame'],'world_frame':cfg['odom_frame']}],
            remappings=[('odometry/filtered','/localization/ekf_raw')]),
            LaunchNode(package='sta_controller',executable='sta_sensor_adapter',output='screen',
                arguments=['--config',str(config),'--output',str(output),'--hardware'])])
    if arg('rviz').lower()=='true':
        rviz=yaml.safe_load((share/'config/localization.rviz').read_text())
        rviz['Visualization Manager']['Displays']=[d for d in rviz['Visualization Manager']['Displays'] if d.get('Name') not in ('Gazebo actual trajectory (blue)','Blower indication')]
        rviz_path=output/'hardware.rviz';rviz_path.write_text(yaml.safe_dump(rviz,sort_keys=False))
        actions.append(LaunchNode(package='rviz2',executable='rviz2',arguments=['-d',str(rviz_path)],parameters=[{'use_sim_time':False}],output='log'))
    print(f'Hardware localization only; motors DISARMED. Native frames must exist in TF. Logs: {output}',flush=True)
    return actions
