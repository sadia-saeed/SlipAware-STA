"""Alias for the disarmed hardware readiness workflow, including fused mode."""
import importlib.util
from pathlib import Path
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    path=Path(get_package_share_directory('sta_controller'))/'launch/sta_hardware.launch.py'
    spec=importlib.util.spec_from_file_location('sta_safe_hardware_launch',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.generate_launch_description()
