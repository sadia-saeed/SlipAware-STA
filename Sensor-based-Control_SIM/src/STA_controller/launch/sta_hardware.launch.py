"""Disarmed hardware localization/readiness. Movement uses interactive sta_hardware."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, IncludeLaunchDescription, RegisterEventHandler, EmitEvent, TimerAction
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def start(context):
    def arg(k):return LaunchConfiguration(k).perform(context)
    mode,operation=arg('localization_mode'),arg('operation')
    if mode!='fused' or operation not in ('check','localization'):
        raise ValueError('Hardware launch supports disarmed check/localization only; use interactive sta_hardware for motion')
    share=Path(get_package_share_directory('sta_controller'));actions=[]
    if mode!='wheel_imu':
        settings={k:arg(k) for k in ('localization_mode','wheel_topic','imu_topic','scan_topic','base_frame','odom_frame','scan_frame')}
        settings.update(hardware='true',gui='false',rviz=arg('rviz'))
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share/'launch/sta_localization.launch.py')),launch_arguments=settings.items()))
    if operation=='check':
        process=ExecuteProcess(cmd=['ros2','run','sta_controller','sta_hardware','check','--session',arg('session'),
            '--results-root',arg('results_root'),'--config',arg('config'),'--localization-mode',mode,
            '--odom-frame',arg('odom_frame'),'--base-frame',arg('base_frame')],output='screen')
        actions.extend([RegisterEventHandler(OnProcessExit(target_action=process,on_exit=[EmitEvent(event=Shutdown(reason='Disarmed hardware readiness finished'))])),TimerAction(period=2.,actions=[process])])
    return actions


def generate_launch_description():
    share=Path(get_package_share_directory('sta_controller'))
    defaults={'localization_mode':'fused','rviz':'false','operation':'check','session':'readiness',
        'results_root':str(Path.cwd()/'hardware_results'),'config':str(share/'config/controller_hardware.yaml'),
        'wheel_topic':'/odom','imu_topic':'/imu','scan_topic':'/scan','base_frame':'base_footprint','odom_frame':'odom','scan_frame':'base_scan'}
    return LaunchDescription([DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()]+[OpaqueFunction(function=start)])
