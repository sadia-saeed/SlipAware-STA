# Hardware: native sensors + fused localization + operator-gated STA

This is the hardware ROS 2 workspace for TurtleBot3 Burger on Humble. Existing
robot bringup must already provide `/odom`, `/imu`, `/scan`, `/cmd_vel` and TF.
The controller reads `/localization/fused_odom` and publishes `Twist` by default.
Verify actual robot topic types and configure the command interface accordingly.
There is no Gazebo truth input and hardware uses `use_sim_time: false`.

## Build and network

From the repository root:

```bash
cd Sensor_based_Control_HARDWARE
source env.bash
rosdep install --from-paths src --ignore-src --rosdistro humble -y
colcon build --base-paths src --symlink-install
source env.bash
```

Use a working Humble/colcon/rosdep installation. RF2O source is included and
`robot_localization` is an external declared dependency. `env.bash` clears other
workspace overlays; an optional sibling `.sta_hardware_deps` overlay is used only
if present. A fresh clone can use the normal rosdep/system dependencies.

Source `env.bash` in **every terminal**. ROS domain 30 is the local default, but
set `ROS_DOMAIN_ID` to the actual robot domain after sourcing if it differs.
Hardware networking requires `ROS_LOCALHOST_ONLY=0`. Verify communication, QoS,
clock synchronization and measured base/laser/IMU TF before any motion.

The hardware profile accounts for the native **5 Hz LDS-01** stream and observed
scan coverage. It uses interval-matched gyro/LiDAR checks, logs rejected updates,
and blocks duplicate localization pipelines. Sensor loss still causes a stop.

## Terminal 1 — localization only, no motor arming

```bash
source env.bash
ros2 launch sta_controller sta_hardware.launch.py operation:=localization
```

Leave this running. It starts the sensor adapters, RF2O and EKF only. Do not start
a second localization pipeline. Topic/frame launch arguments are `wheel_topic`,
`imu_topic`, `scan_topic`, `base_frame`, `odom_frame` and `scan_frame`.

## Terminal 2 — check, then an operator-controlled session

From the same workspace:

```bash
source env.bash
ros2 run sta_controller sta_hardware check --session "check_$(date +%Y%m%d_%H%M%S)"
```

This checks the already-running pipeline without arming motion. Alternatively,
`ros2 launch sta_controller sta_hardware_check.launch.py` starts a temporary
pipeline and performs the check; use that alternative only when Terminal 1 is
not already running.

For the cautious profile used by the selected completed hardware trials:

```bash
source env.bash
ros2 run sta_controller sta_hardware run \
  --session "hardware_$(date +%Y%m%d_%H%M%S)" \
  --config src/STA_controller/config/controller_hardware_nominal.yaml
```

The operator must complete the interactive gate. The profile keeps the original
STA gains and 0.5 m amplitudes, uses **0.08 rad/s** (78.54 s geometric period), and
caps commands at **0.12 m/s** and **0.8 rad/s**. The controller approaches the fixed
start, aligns, follows the complete reference, then sends zero commands.
The faster default profile remains configurable; it is not the profile of the
two selected hardware examples.

**Before arming:** independently verify receiver-side command timeout, physical
emergency stopping, clear space and continuous on-site supervision. The CLI
requires timeout evidence and an explicit `ARM run <session>` confirmation.
Do not bypass a failed check, automatically restart after a fault, or perform
hardware blower tests through this software. No command in this README should
be interpreted as permission for unattended movement.

### Calibration and gain selection

Calibration is a separate operator-gated operation using native wheel odometry
and independent measurements, not estimated fused position as ground truth:

```bash
ros2 run sta_controller sta_hardware calibrate --session calibration_01
```

Choose unique session names. Custom STA gains remain explicit CLI options; for
example, an explicit selection of the existing defaults is:

```bash
ros2 run sta_controller sta_hardware run --session run_explicit_gains \
  --config src/STA_controller/config/controller_hardware_nominal.yaml \
  --k11 0.12 --k12 0.01 --k21 0.4 --k22 0.03
```

Change gains only under a separately reviewed, supervised experiment.

## Terminal 3 — read-only method dashboard

```bash
source env.bash
ros2 launch sta_controller sta_visualization.launch.py use_sim_time:=false
```

The dashboard shows encoder/IMU/LiDAR → RF2O → slip detection → EKF, source rates,
estimated pose/uncertainty, trajectory estimates, wheel/RF2O speed agreement and
the **actual published EKF wheel-input covariance**. Increasing covariance means
reduced wheel confidence; it is not a displayed Kalman gain. The observer
publishes visualization markers only, at 2 Hz. Closing it leaves control and
localization running. Reference is white, fused green, encoder amber, RF2O blue;
none of those hardware curves is independent ground truth.

For the physical-scene view instead:

```bash
rviz2 -d src/STA_controller/config/hardware.rviz --ros-args -p use_sim_time:=false
```

That view shows desired/estimated paths, fused pose and real LiDAR returns,
without a nonexistent Gazebo ground-truth path. The same method dashboard can be
used in simulation; see the [simulation guide](../Sensor-based-Control_SIM/README.md).

## Results and export

The run writes CSVs, status/metrics and `trajectory_comparison.png` automatically
under `hardware_results/<session>/` (Git-ignored). To export an existing session:

```bash
ros2 run sta_controller sta_hardware export --session YOUR_SESSION_NAME
```

The command prints the results ZIP path. Hardware plots and RMSE describe the
**fused estimated trajectory**, not independently measured physical accuracy.
Only two selected completed runs are published in
[`../results/hardware`](../results/hardware); their manual-blower labels are
inferred and force/timing was not logged.

Focused tests, with no robot motion:

```bash
source env.bash
ROS_DOMAIN_ID=99 ROS_LOCALHOST_ONLY=1 python3 -m pytest -q \
  src/STA_controller/tests/test_final_localization.py \
  src/STA_controller/tests/test_method_dashboard.py
```
