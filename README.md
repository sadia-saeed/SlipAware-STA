# TurtleBot3 Trajectory Tracking with Slip-Aware Localization

**Super-Twisting Algorithm (STA) · RF2O LiDAR Odometry · Adaptive EKF · ROS 2 Humble**

A TurtleBot3 Burger research project for **figure-eight trajectory tracking under external disturbances**. The original STA controller follows the reference path, while a slip-aware localization pipeline helps it retain useful position feedback when wheel encoders become unreliable.

## Super-Twisting Controller (STA)

The trajectory-tracking controller follows [Rochel et al. (2022)](https://doi.org/10.1016/j.conengprac.2022.105078),
who applied the Super-Twisting Algorithm to an uncertain unicycle robot.
It combines a desired reference trajectory with the estimated robot pose
supplied by the localization system. Longitudinal, lateral and heading errors
are expressed in the robot frame, then combined into two sliding surfaces.
The Super-Twisting law generates correction terms that are combined with
reference velocities to obtain linear and angular velocity commands. These
commands pass through the existing actuator limits and safety checks before
publication on `/cmd_vel`.

```mermaid
flowchart TD
    REF["Desired Trajectory"] --> ERR["Body-Frame Tracking Errors"]
    POSE["Estimated Robot Pose"] --> ERR
    ERR --> SURF["Two Sliding Surfaces"]
    SURF --> STA["Super-Twisting Control Law"]
    STA --> CMD["Linear and Angular Velocity"]
    CMD --> ROBOT["/cmd_vel → TurtleBot3"]
```

**Detailed formulation:** [STA Controller — Mathematical Model and Control Design](docs/STA_CONTROLLER.md)

## System overview

```mermaid
flowchart TD
    W["Wheel odometry + IMU"] --> EKF["Slip-aware EKF"]
    L["LiDAR scans"] --> RF["RF2O odometry"] --> EKF
    EKF -->|"Estimated pose: x, y, heading"| STA["Original STA controller"]
    REF["Figure-eight reference"] --> STA
    STA --> SAFE["Command limits + safety checks"] --> BOT["TurtleBot3"]
```

**In one sentence:** Sensors estimate where the robot is → the EKF reduces the influence of slipping wheels → STA computes the motion command → safety checks limit or stop the command.

The controller publishes `geometry_msgs/Twist` to `/cmd_vel`. The finalized localization output is `/localization/fused_odom`. **Gazebo ground truth is used only to evaluate simulation accuracy**, never as a controller or EKF input.

### Why these components?

| Component | Role |
|---|---|
| **STA controller** | Tracks the figure-eight using body-frame longitudinal, lateral, and heading errors. |
| **Wheel encoders** | Provide useful forward-motion information during normal rolling, but can be misleading during slip. |
| **IMU** | Provides orientation and angular-motion measurements. |
| **RF2O** | Estimates relative robot movement from consecutive 2D LiDAR scans, independently of wheel travel. |
| **Slip detector** | Detects persistent wheel–LiDAR motion disagreement and adjusts wheel-measurement confidence. |
| **Adaptive EKF** | Fuses validated wheel, IMU, and RF2O measurements into a 2D pose estimate. |
| **Safety layer** | Enforces command limits, freshness checks, and hardware-specific arming/stop requirements. |

### What happens when the wheels slip?

1. **Normal rolling:** Wheel velocity, IMU, and LiDAR motion broadly agree; the EKF uses their available information.
2. **Suspected slip:** The wheel and RF2O estimates disagree persistently. The detector inflates wheel-motion covariance and relaxes the normal rolling lateral-velocity constraint, so reliable LiDAR measurements have greater relative influence.
3. **Unsafe localization:** Invalid or stale feedback triggers a latched stop instead of allowing the controller to continue on an untrustworthy pose.

**Important distinction:** RF2O provides *local, relative odometry*, not an absolute position on a saved map. It can drift over time. We therefore use RF2O + EKF for **map-free local tracking**; SLAM/AMCL could be evaluated separately if global, map-based localization is required.

## Repository layout

This repository contains **two independently buildable ROS 2 workspaces**. Each includes the `sta_controller` package and vendored `rf2o_laser_odometry` source.

| Workspace | Use it for | Setup and launch |
|---|---|---|
| [`Sensor-based-Control_SIM`](Sensor-based-Control_SIM/README.md) | Gazebo Classic, configurable blower, and ground-truth evaluation | [Simulation instructions](Sensor-based-Control_SIM/README.md) |
| [`Sensor_based_Control_HARDWARE`](Sensor_based_Control_HARDWARE/README.md) | Native TurtleBot3 sensors, readiness checks, supervised tracking, and logging | [Hardware instructions](Sensor_based_Control_HARDWARE/README.md) |

**Build inside the workspace you intend to run**, not at this repository root. Source only that workspace's overlay in the relevant terminal. Do not mix the simulation and hardware installations.

### Controller settings

| Setting | Simulation example | Selected hardware examples |
|---|---|---|
| Trajectory | Figure-eight | Figure-eight |
| Amplitudes | 0.5 m × 0.5 m | 0.5 m × 0.5 m |
| Angular frequency | 0.13 rad/s | 0.08 rad/s |
| Geometric period | 48.33 s | 78.54 s |
| STA gains `[k11, k12, k21, k22]` | `[0.12, 0.01, 0.4, 0.03]` | `[0.12, 0.01, 0.4, 0.03]` |
| Example command caps | See simulation configuration | 0.12 m/s; 0.8 rad/s |

Initial approach and final alignment may add time beyond the geometric period. Because the profiles differ, **simulation and hardware RMSE values are not a controlled head-to-head comparison**.

**Source code:** [STA equations](Sensor_based_Control_HARDWARE/src/STA_controller/sta_controller/super_twisting.py) · [Controller and reference](Sensor_based_Control_HARDWARE/src/STA_controller/sta_controller/turtlebot3_controller.py) · [Localization sensor adapter](Sensor_based_Control_HARDWARE/src/STA_controller/sta_controller/localization/sensor_adapter.py)

### Localization implementation notes

- The EKF uses **wheel forward velocity**, not wheel pose and yaw fused again alongside IMU data. The normal-rolling lateral-velocity constraint is relaxed when slip is suspected.
- RF2O provides relative-odometry position updates. The estimator accounts for increasing uncertainty with travel; scan coverage, geometry, motion consistency, and timing are checked conservatively.
- IMU orientation and angular velocity are transformed to the robot base frame. On hardware, gyro motion is compared over the same interval as LiDAR motion.
- A single stationary native-odometry pose initializes the EKF coordinate frame. There is **no continuous wheel-pose substitution** or ground-truth correction.
- The native odometry publisher owns its odometry TF. EKF/RF2O TF publishing is disabled to avoid competing `odom → base_link` transforms.
- Invalid or stale localization latches a stop. Hardware also requires operator arming, receiver-timeout verification, and an independent emergency stop.

See `src/STA_controller/config/localization.yaml`, `ekf_localization.yaml`, and `controller_hardware.yaml` **inside either workspace**. RF2O has no trustworthy native scan-matching quality score in this integration; the checks above do not prove every estimate is correct.

## Results

The tables below summarize **two selected completed simulation runs and two selected completed hardware runs**. They are illustrative examples, not aggregate statistics. Four curated result folders, their original artifacts, configuration snapshots, and provenance are tracked in the [selection manifest](results/manifest.json).

### Gazebo simulation — true position available

Gazebo ground truth is aligned once to the odometry origin **for offline evaluation only**.

| Experiment | True tracking RMSE | Fused localization RMSE | Final true position error | Reference completed |
|---|---:|---:|---:|---|
| [No blower](results/simulation/nominal) | **22.9 mm** | 21.8 mm | 29.5 mm | Yes |
| [3.2 N blower](results/simulation/blower) | **54.2 mm** | 24.4 mm | 31.2 mm | Yes |

The blower experiment used an **uncalibrated equivalent 3.2 N** force at the robot's center of mass, directed along body −X from **2 to 12 seconds** of tracking. True tracking RMSE was **113.8 mm during forcing** and **21.1 mm afterward**, with a **197.5 mm peak**. The saved evaluator reported recovery under a 50 mm / 1 s confirmation criterion. This does **not** establish reliable recovery for other runs or stronger forces.

| No blower | 3.2 N blower |
|---|---|
| ![Simulation without blower](results/simulation/nominal/trajectory_comparison.png) | ![Simulation with blower](results/simulation/blower/trajectory_comparison.png) |
| [Watch without blower — MP4, 69 s](results/simulation/nominal/without_blower_sim.mp4) | [Watch with blower — MP4, 69 s](results/simulation/blower/with_blower_sim.mp4) |

These recordings demonstrate the two simulation conditions. Reported errors
come from the saved CSV runs.

**Plot legend:** dashed white = desired path · green = fused estimate · blue = Gazebo truth · orange = blower-active segment. White–blue separation measures **true tracking error**; green–blue separation measures **localization error**.

Additional diagnostics: [nominal localization errors](results/simulation/nominal/localization_errors.png) · [nominal velocity/slip](results/simulation/nominal/velocity_slip.png) · [blower localization errors](results/simulation/blower/localization_errors.png) · [blower velocity/slip](results/simulation/blower/velocity_slip.png).

### Real TurtleBot3 — estimated position only

**No independent physical ground truth was recorded.** The errors below are calculated **against the fused pose estimate**, not measured true tracking or localization accuracy.

| Recorded run | Estimated tracking RMSE | Estimated final error | Reference completed |
|---|---:|---:|---|
| [Nominal-like run](results/hardware/nominal) | **14.4 mm** | 20.1 mm | Yes |
| [Disturbed run (possible manual blower)](results/hardware/disturbed) | **65.3 mm** | 22.5 mm | Yes |

The nominal trace is smooth and completes the figure-eight. The disturbed trace includes an excursion in the upper-left loop, then returns toward the estimated reference. The recorded IDs are `hardware_20261208_170128` and `hardware_20261208_171001`.

**Disturbance caveat:** A manual blower was recalled for the later run, but blower state, force, and timing were **not instrumented**. The plots alone cannot identify the cause of the excursion or establish true physical recovery.

| Nominal-like run | Disturbed run |
|---|---|
| ![Hardware nominal estimated trajectory](results/hardware/nominal/trajectory_comparison.png) | ![Hardware disturbed estimated trajectory](results/hardware/disturbed/trajectory_comparison.png) |

**Hardware blower demonstration — 2 min 4 s**

[![Hardware blower test with live RViz fusion dashboard — click to open the full video](results/hardware/disturbed/hardware_blower_preview.gif)](results/hardware/disturbed/final_hardware_with_blower.mp4)

[Watch or download the full hardware blower recording (MP4)](results/hardware/disturbed/final_hardware_with_blower.mp4).
The animated preview shows a 12-second excerpt at normal speed. The full recording
shows the physical robot and live RViz dashboard; the numerical results above
come from the saved CSV runs.


Failed, interrupted, and redundant runs are not included here; they were archived locally during cleanup. The curated examples must not be interpreted as a full reliability assessment.

## Run and visualize

Start from the README corresponding to your environment:

- **Simulation:** [Gazebo launch, blower configuration, ground-truth evaluation, and plots](Sensor-based-Control_SIM/README.md).
- **Real robot:** [Native localization, disarmed readiness checks, calibration, operator-gated tracking, gains, and export](Sensor_based_Control_HARDWARE/README.md).

The read-only RViz method dashboard displays sensor activity, RF2O/wheel motion agreement, slip/uncertainty information, and the wheel-input covariance used by the EKF. It is also available in simulation with `use_sim_time:=true`.

![Read-only method-dashboard preview](assets/method_dashboard_preview.png)

*Dashboard illustration from a separate saved recording (`20261207_201035`), **not** an additional benchmark. A missing raw-scan recording is shown as “Waiting for data”.*

The dashboard **does not** publish motion commands, change gains, reset localization, or start the robot. Real-hardware views do not contain Gazebo ground truth.

## Safety and scope

- Physical tracking requires supervised setup, verified sensor timing/TF, explicit operator arming, an independent emergency stop, and receiver-side command timeout protection.
- A complete reference period is **not the same as perfect physical tracking or disturbance rejection**.
- The EKF improves observability under some slip conditions; it cannot overcome insufficient traction or motor authority.
- Localization can still fail if LiDAR geometry is poor, scan matching is unreliable, or measurements become stale.

## License and acknowledgments

The original STA package declares **Apache-2.0**; see [LICENSE](LICENSE). Vendored **MAPIRlab RF2O** retains its own **GPL-3.0** license, notices, and upstream README in each workspace; the pinned upstream revision is recorded in `UPSTREAM_REVISION`. The EKF comes from the external ROS 2 `robot_localization` package. Third-party license obligations remain in effect.
