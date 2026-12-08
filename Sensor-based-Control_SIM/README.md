# Simulation: Gazebo + fused localization + STA

This is an independent ROS 2 workspace for Ubuntu 22.04 / ROS 2 Humble,
Gazebo Classic and TurtleBot3 Burger. Build and source it separately from the
hardware workspace. The controller reads `/localization/fused_odom`; Gazebo truth
is used only by the independent evaluator.

## Build

From the repository root:

```bash
cd Sensor-based-Control_SIM
source env.bash
rosdep install --from-paths src --ignore-src --rosdistro humble -y
colcon build --base-paths src --symlink-install
source env.bash
```

This requires a working Humble installation, colcon and initialized rosdep.
RF2O source is included. `robot_localization`, Gazebo ROS, TurtleBot3 assets,
RViz, Eigen and Python dependencies are declared in the package metadata.
Do not source the hardware workspace in the same terminal afterward.

## Run a complete figure-eight

From this workspace, choose **one** command:

```bash
source env.bash
# Without blower
ros2 launch sta_controller sta_localization.launch.py force_n:=0 rviz:=true
```

```bash
source env.bash
# With the recorded 3.2 N equivalent COM load
ros2 launch sta_controller sta_localization.launch.py force_n:=3.2 rviz:=true
```

The launch starts Gazebo, RF2O, the existing robot_localization EKF, sensor/slip
adapters, the original STA controller, logging and optional trajectory RViz.
The robot first approaches `(0.5, 0.5)` m and aligns its heading. The reference
clock starts after that sequence. The force begins **2 s after tracking starts**,
lasts **10 s**, and points in body −X at the center of mass.

`tracking_seconds:=0` is the default: wait for the full configured reference and
normal controller finish. The 0.13 rad/s reference has a 48.33 s geometric period;
approach, velocity ramps and finish alignment add elapsed time. Existing stop
conditions and actuator limits remain active.

| Argument | Meaning |
|---|---|
| `force_n:=0` | Blower off |
| `force_n:=3.2` | Saved demonstration load, not a calibrated real-blower strength |
| `tracking_seconds:=15` | Short diagnostic interruption, not full trajectory completion |
| `gui:=false` | Headless Gazebo; reduces GUI load |
| `rviz:=true` | Physical-scene trajectory view |
| `output_dir:=/absolute/new/path` | New output directory; existing experiments are not overwritten |

Force magnitude is configurable, but a different value is not a validated load
case. Strong forces, poor scan matching or stale feedback may correctly trigger
a latched stop. Do not disable those guards or increase their limits to force a
successful result. Close Gazebo or press Ctrl+C to stop the launch. In GUI mode,
the stopped scene remains available after the observer finishes.

## Read-only method dashboard — another terminal

The hardware method dashboard is also available here. To use it **instead of**
the trajectory-only RViz window, use this in the first terminal:

```bash
source env.bash
ros2 launch sta_controller sta_localization.launch.py force_n:=0 rviz:=false real_time_factor:=0.5
```

Half-speed playback gives this laptop time to render both GUIs. Only the Gazebo
update pacing changes: the 1 ms integration step, direct solver, physical
parameters, sensor rates per simulation second, reference, gains and safety
thresholds stay unchanged. `real_time_factor:=1.0` retains the original pacing;
use it when the machine can maintain fresh feedback.

Leave the Gazebo terminal running. `env.bash` raises Cyclone DDS's automatic
participant limit to 100 so the simulator, EKF, controller, dashboard, RViz and
ROS CLI can coexist. Source it again in **both terminals** after updating.
An explicit `CYCLONEDDS_URI` overrides this default and must allow enough
participants. The prepared IMU feed is capped at 50 Hz with a five-sample EKF queue to
avoid lag-smoothing backlog under GUI load; the raw simulated IMU stays 200 Hz,
measurement stamps and all safety timeouts are preserved.

Then, in a second terminal, from this workspace:

```bash
source env.bash
export ROS_DOMAIN_ID=87
export ROS_LOCALHOST_ONLY=1
ros2 launch sta_controller sta_visualization.launch.py use_sim_time:=true
```

The experiment launcher isolates its child nodes on domain **87**, localhost
only, and Gazebo master port **11387**. The second terminal must match that ROS
domain and use simulation time. The dashboard observes sensor rates, wheel/RF2O
motion, slip status, measured wheel-input covariance and estimated trajectories.
It publishes markers only; it does not start control or change localization.
Close its RViz window independently of the experiment.

In the physical-scene view, dashed white is desired, green is fused estimated
motion, blue is Gazebo actual motion, and orange indicates forcing. The method
dashboard has its own legend: reference white, fused green, encoder amber,
RF2O blue. RF2O blue in that dashboard is **not** Gazebo ground truth.

## Results and checks

New run outputs are saved under this workspace's `results/final_frozen/` and are
Git-ignored. Each run automatically saves `tracking.csv`, `localization.csv`,
`tracking_metrics.json`, `localization_metrics.json`, `experiment_status.json`
and `trajectory_comparison.png`. Inspect fault/completion fields as well as RMSE.
Reference completion does not, by itself, establish physical tracking accuracy.

Only two selected completed simulation runs are published in
[`../results/simulation`](../results/simulation). Their provenance/configuration
snapshots explain which saved conditions the numbers describe.

Focused checks, without launching a robot or Gazebo:

```bash
source env.bash
ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1 python3 -m pytest -q \
  src/STA_controller/tests/test_final_localization.py \
  src/STA_controller/tests/test_method_dashboard.py
```
