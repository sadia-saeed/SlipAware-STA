"""Read-only visualization. Keep the existing robot and localization running."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory('sta_controller'))
    use_sim_time=ParameterValue(LaunchConfiguration('use_sim_time'),value_type=bool)
    observer = Node(package='sta_controller', executable='sta_method_dashboard',
                    name='sta_method_dashboard', output='screen',
                    parameters=[{'use_sim_time': use_sim_time}])
    viewer = Node(package='rviz2', executable='rviz2', name='sta_method_rviz',
                  arguments=['-d', str(share/'config/method_dashboard.rviz')],
                  parameters=[{'use_sim_time': use_sim_time}],
                  additional_env={
                      'GTK_PATH': '', 'GTK_EXE_PREFIX': '', 'GTK_IM_MODULE_FILE': '', 'GTK_MODULES': '',
                      'GIO_MODULE_DIR': '', 'GDK_PIXBUF_MODULE_FILE': '', 'GDK_PIXBUF_MODULEDIR': '',
                      'QT_STYLE_OVERRIDE': 'Fusion', 'QT_QPA_PLATFORMTHEME': '', 'QT_IM_MODULE': 'xim',
                  },
                  condition=IfCondition(LaunchConfiguration('rviz')), output='log')
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='false'), observer, viewer,
        RegisterEventHandler(OnProcessExit(target_action=viewer,
            on_exit=[EmitEvent(event=Shutdown(reason='Method visualization closed'))])),
        RegisterEventHandler(OnProcessExit(target_action=observer,
            on_exit=[EmitEvent(event=Shutdown(reason='Method visualization observer stopped'))])),
    ])
