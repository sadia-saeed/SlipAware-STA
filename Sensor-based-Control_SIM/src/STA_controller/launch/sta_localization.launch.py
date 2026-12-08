"""Bounded RF2O comparison using the existing model, controller and wrench runner."""
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import time
import xml.etree.ElementTree as ET

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import yaml


def start(context):
    def arg(key):return LaunchConfiguration(key).perform(context)
    mode=arg('localization_mode')
    if mode!='fused':raise ValueError('Final deployment supports fused feedback only; use the preserved research backup for standalone modes')
    cfgpath=Path(get_package_share_directory('sta_controller'))/'config/localization.yaml';cfg=yaml.safe_load(cfgpath.read_text())
    if arg('hardware').lower()=='true':
        from sta_controller.localization.sensor_adapter import hardware_launch_actions
        return hardware_launch_actions(context,cfg)
    from sta_controller.experiments import PACKAGE_SOURCE, WORKSPACE, isolated_environment, prepare_run, dump
    from sta_controller.gazebo_disturbance import make_trial
    from sta_controller.makita_blower import override_load_case
    from sta_controller.simulation_model import generate_world
    settings=yaml.safe_load((PACKAGE_SOURCE/'config/makita_dub184_hardware_match.yaml').read_text())
    # Pacing only: preserve the 1 ms step, solver, sensors and controller timing.
    pace=float(arg('real_time_factor'))
    if not __import__('math').isfinite(pace) or not 0<pace<=4:raise ValueError('real_time_factor must be finite in (0, 4]')
    settings['simulation']['real_time_factor']=pace
    force=float(arg('force_n'));duration=float(arg('tracking_seconds'))
    if duration<0 or not __import__('math').isfinite(duration):raise ValueError('tracking_seconds must be finite and nonnegative; 0 means full reference')
    settings=override_load_case(settings,force_n=force,force_start=2.,force_duration=10.,
                               direction='-x',frame='body',application='com',controller_mode='sta')
    config,definition=make_trial(settings,baseline=(force==0))
    definition['physical'].update(lidar_enabled=True,lidar_update_rate=cfg['lidar_update_rate'])
    definition['controller_overrides']['odom_topic']=cfg['fused_odom_topic']
    # Existing phase2 launch owns Gazebo, native odom and the wrench. This flag
    # suppresses only its controller; start the same controller below after RF2O.
    definition['external_controller']=True
    commit=cfg['rf2o_upstream_commit']
    definition['localization']={'mode':mode,'settings':cfg,'observation_tracking_seconds':duration,'full_trajectory':duration==0,
        'configured_reference_period':definition['duration'],
        'rf2o':{'repository':'https://github.com/MAPIRlab/rf2o_laser_odometry','branch':'ros2','commit':commit,
                 'integration_fixes':['unit initial quaternion','retry missing TF','publish only successful estimates']}}
    destination=arg('output_dir')
    if not destination:
        destination=WORKSPACE/'results/final_frozen'/('nominal' if force==0 else 'blower')
        if destination.exists():
            destination=destination.parent/'runs'/(destination.name+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    output=Path(destination).expanduser().resolve()
    try:
        connection=socket.create_connection(('127.0.0.1',config['simulation']['gazebo_port']),timeout=.2)
    except OSError:pass
    else:
        connection.close();raise RuntimeError('Isolated Gazebo port already occupied; stop the previous comparison')
    metadata=prepare_run(definition,output,config)
    share=Path(get_package_share_directory('sta_controller'))
    generate_world(share/'worlds/localization_test.world',output/'world.world',metadata['real_time_factor'],**metadata['physics'])
    metadata['localization']['world_sha256']=hashlib.sha256((output/'world.world').read_bytes()).hexdigest()
    metadata['localization']['ekf_config_sha256']=hashlib.sha256((PACKAGE_SOURCE/'config/ekf_localization.yaml').read_bytes()).hexdigest()
    dump(output/'scenario.json',metadata)
    # Child processes remain on the existing dedicated simulation domain/port.
    os.environ.update(isolated_environment(config))
    sdf=ET.parse(output/'model.sdf')
    link=sdf.find('.//link[@name="base_scan"]');sensor=link.find('sensor[@type="ray"]')
    mount=[float(x) for x in sensor.findtext('pose','0 0 0 0 0 0').split()]
    linkpose=[float(x) for x in link.findtext('pose','0 0 0 0 0 0').split()]
    if any(abs(x)>1e-9 for x in mount[3:]+linkpose):
        raise RuntimeError('Unexpected rotated/translated LiDAR link; resolve full mounting transform before proceeding')
    rf2o=Node(package='rf2o_laser_odometry',executable='rf2o_laser_odometry_node',name='rf2o',output='log',
        parameters=[{'use_sim_time':True,'laser_scan_topic':cfg['rf2o_scan_topic'],
                     'odom_topic':cfg['raw_odom_topic'],'base_frame_id':cfg['base_frame'],
                     'odom_frame_id':'rf2o_odom','publish_tf':False,'init_pose_from_topic':'','freq':30.0}],
        arguments=['--ros-args','--log-level','error'])
    adapter=Node(package='sta_controller',executable='sta_lidar_odometry',output='screen',
        arguments=['--config',str(cfgpath),'--output',str(output),'--mount',*[str(x) for x in mount[:3]]])
    observer=Node(package='sta_controller',executable='sta_localization_compare',output='screen',
        arguments=['--output',str(output),'--duration',str(duration)])
    controller=Node(package='sta_controller',executable='sta_phase2_controller',name='sta_controller',
        parameters=[str(output/'controller.yaml')],output='screen')
    waiting_since=time.monotonic()
    def ready(context):
        if (output/'lidar_fault.json').exists() or (output/'localization_fault.json').exists():return []
        if (output/'fused_ready.json').exists():return [controller]
        if time.monotonic()-waiting_since>45:
            (output/'lidar_fault.json').write_text(json.dumps({'reason':'RF2O startup timeout'}));return []
        return [TimerAction(period=.1,actions=[OpaqueFunction(function=ready)])]
    print(f'LOCALIZATION {mode}: {output}; 3.2 N protocol, requested force {force:g} N',flush=True)
    fusion=[]
    if mode=='fused':
        fusion=[Node(package='robot_localization',executable='ekf_node',name='ekf_filter_node',
            parameters=[str(share/'config/ekf_localization.yaml'),{'use_sim_time':True}],
            remappings=[('odometry/filtered','/localization/ekf_raw')],output='log'),
            Node(package='sta_controller',executable='sta_sensor_adapter',
                arguments=['--config',str(cfgpath),'--output',str(output)],output='screen')]
    visualization=[]
    if arg('rviz').lower()=='true':
        visualization=[Node(package='rviz2',executable='rviz2',name='localization_rviz',
            arguments=['-d',str(share/'config/localization.rviz')],parameters=[{'use_sim_time':True}],output='log')]
    return visualization+fusion+[rf2o,adapter,observer,
        RegisterEventHandler(OnProcessExit(target_action=observer,on_exit=(lambda event, context: []) if arg('gui').lower()=='true' else [EmitEvent(event=Shutdown(reason='Localization experiment finished'))])),
        RegisterEventHandler(OnProcessExit(target_action=adapter,on_exit=[EmitEvent(event=Shutdown(reason='LiDAR adapter exited'))])),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share/'launch/sta_phase2.launch.py')),
            launch_arguments={'run_directory':str(output),'gui':arg('gui')}.items()),
        TimerAction(period=.1,actions=[OpaqueFunction(function=ready)])]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('hardware',default_value='false'),
        DeclareLaunchArgument('wheel_topic',default_value='/odom'),DeclareLaunchArgument('imu_topic',default_value='/imu'),
        DeclareLaunchArgument('scan_topic',default_value='/scan'),DeclareLaunchArgument('base_frame',default_value='base_footprint'),
        DeclareLaunchArgument('odom_frame',default_value='odom'),DeclareLaunchArgument('scan_frame',default_value='base_scan'),
        DeclareLaunchArgument('localization_mode',default_value='fused',choices=['fused']),
        DeclareLaunchArgument('force_n',default_value='0'),DeclareLaunchArgument('tracking_seconds',default_value='0'),
        DeclareLaunchArgument('real_time_factor',default_value='1.0'),
        DeclareLaunchArgument('gui',default_value='true'),DeclareLaunchArgument('rviz',default_value='false'),DeclareLaunchArgument('output_dir',default_value=''),OpaqueFunction(function=start)])
