from glob import glob
from setuptools import setup

setup(
    name='sta_controller', version='0.1.0', packages=['sta_controller', 'sta_controller.localization'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/sta_controller']),
        ('share/sta_controller', ['package.xml']),
        ('share/sta_controller/launch', glob('launch/*.launch.py')),
        ('share/sta_controller/config', ['config/'+name for name in ('controller_baseline.yaml','domain_randomization.yaml','makita_dub184_hardware_match.yaml','controller_hardware.yaml','controller_hardware_nominal.yaml','localization.yaml','ekf_localization.yaml','localization.rviz','hardware.rviz','method_dashboard.rviz')]),
        ('share/sta_controller/worlds', glob('worlds/*.world')),
        ('share/sta_controller/scripts', glob('scripts/*.py')),
        ('share/sta_controller/plot_tools', [
            '../../plot_tools/plot_tracking.py', '../../plot_tools/experiment_report.py',
            '../../plot_tools/export_results.py']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    package_data={'sta_controller': ['jet_mesh_sampler.cpp']},
    maintainer='uhreed', maintainer_email='ureedhussain214@gmail.com',
    description='Super-twisting unicycle trajectory tracking', license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={'console_scripts': [
        'sta_method_dashboard = sta_controller.method_dashboard:main',
        'sta_sensor_adapter = sta_controller.localization.sensor_adapter:main',
        'sta_lidar_odometry = sta_controller.localization.lidar_odometry:main',
        'sta_localization_compare = sta_controller.localization.localization_compare:main',
        'sta_phase2_controller = sta_controller.simulation_interfaces:controller_main',
        'sta_simulation_interfaces = sta_controller.simulation_interfaces:interfaces_main',
        'sta_hardware = sta_controller.hardware:main',
    ]},
)
