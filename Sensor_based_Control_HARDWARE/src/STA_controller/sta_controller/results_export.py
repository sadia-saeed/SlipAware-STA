"""Start the installed read-only exporter after the robot controller closes."""
import importlib.util
from pathlib import Path


def start_results_export(log_path):
    from ament_index_python.packages import get_package_share_directory
    script = Path(get_package_share_directory('sta_controller'))/'plot_tools'/'export_results.py'
    spec = importlib.util.spec_from_file_location('sta_postrun_export', script)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f'Results exporter is not installed: {script}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.queue_export(Path(log_path))
