# TurtleBot3: Super-Twisting Trajectory Tracking with Slip-Aware Localization

```mermaid
flowchart LR
    R["Figure-eight reference"] --> E["Body-frame tracking errors"]
    P["Estimated robot pose"] --> E
    E --> S["Sliding surfaces + super-twisting law"]
    S --> L["Velocity, wheel-speed and slew limits"]
    L --> C["/cmd_vel"] --> B["TurtleBot3"]
    D["External disturbance / wheel slip"] --> B
    B --> F["Sensor feedback"] --> P
```

This project implements an experimental **super-twisting sliding-mode controller
(STA)** for TurtleBot3 Burger figure-eight tracking. It addresses two connected
problems: following a moving reference under disturbances, and maintaining useful
position feedback when wheel encoders become inaccurate during slip.

The controller computes longitudinal, lateral and heading errors in the robot
frame. Its two sliding surfaces drive linear and angular velocity corrections.
Actuator limits and safety checks surround the original control law. A controller
cannot correct a position error it cannot observe, so localization is part of the
tracking system rather than just a plotting tool.

**This is research software, not a certified motion or localization system.** The
saved examples show completed runs; they do not prove robustness under arbitrary
forces, surfaces, geometry or sensor failures.

## Implementation

```mermaid
flowchart TD
    SIM["Gazebo Classic: robot + real simulated sensors"] --> INPUT["Wheel odometry / IMU / LaserScan"]
    HW["Real Burger: existing bringup + native sensors"] --> INPUT
    INPUT --> LOC["RF2O + sensor validation + slip-aware EKF"]
    LOC --> O["/localization/fused_odom"]
    O --> STA["Original STA controller at 30 Hz"]
    STA --> SAFE["Command limits + freshness watchdogs"]
    SAFE --> CMD["geometry_msgs/Twist on /cmd_vel"]
    ARM["Hardware only: readiness + explicit operator arming"] --> SAFE
    LOC -.-> LOG["CSV, JSON, plots and read-only RViz dashboard"]
    SIM -.-> GT["Gazebo ground truth: offline evaluation only"]
```

There are **two independently buildable ROS 2 workspaces**. Each contains the
`sta_controller` package and vendored `rf2o_laser_odometry` source. Build inside
one workspace, not at this repository root; source only that workspace's overlay
in a terminal. The STA equations and figure-eight implementation are shared.

| Workspace | Purpose | Launch instructions |
|---|---|---|
| `Sensor-based-Control_SIM` | Gazebo, configurable physical blower, truth-based evaluation | [Simulation README](Sensor-based-Control_SIM/README.md) |
| `Sensor_based_Control_HARDWARE` | Native robot sensors, operator-gated tracking and visualization | [Hardware README](Sensor_based_Control_HARDWARE/README.md) |

Default STA gains are **`[k11, k12, k21, k22] = [0.12, 0.01, 0.4, 0.03]`**.
Both trajectory amplitudes are **0.5 m**. The simulation example uses frequency
**0.13 rad/s** (48.33 s geometric period). The selected hardware examples use the
cautious **0.08 rad/s** profile (78.54 s), with 0.12 m/s and 0.8 rad/s command caps.
Initial approach and any final alignment add time beyond the geometric period.
These are different operating profiles, so their RMSE values are not a controlled
simulation-versus-hardware benchmark.

Controller source: [STA equations](Sensor_based_Control_HARDWARE/src/STA_controller/sta_controller/super_twisting.py),
[reference/controller wrapper](Sensor_based_Control_HARDWARE/src/STA_controller/sta_controller/turtlebot3_controller.py),
and [sensor adapter](Sensor_based_Control_HARDWARE/src/STA_controller/sta_controller/localization/sensor_adapter.py).

## How the EKF is used

```mermaid
flowchart LR
    W["Wheel odometry: forward velocity"] --> A["Validated wheel measurement"]
    V["Normal rolling: lateral velocity = 0"] --> A
    SC["LiDAR /scan"] --> RF["Existing RF2O"] --> LP["Validated LiDAR position"]
    W --> SD["Persistent wheel / LiDAR motion disagreement"]
    RF --> SD
    SD --> CV["Hysteresis: inflate wheel-motion covariance during slip"] --> A
    A --> EKF["robot_localization EKF: 2D"]
    LP --> EKF
    IMU["IMU: heading + angular velocity"] --> EKF
    EKF --> G["Freshness / validity gate"] --> OUT["/localization/fused_odom"]
    OUT --> STA["STA feedback"]
```

- Wheel **pose and yaw are not fused again** alongside the IMU. The EKF uses
  wheel forward velocity and a rolling lateral constraint, relaxed on slip.
- RF2O supplies relative-odometry position updates. Its uncertainty grows with
  travel; this is not absolute map localization and it can accumulate drift.
- IMU orientation and gyro measurements are transformed into the base frame.
  The hardware adapter compares gyro motion over the same interval as LiDAR.
- A single stationary native-odometry pose initializes the EKF coordinate frame
  before tracking. There is no ongoing wheel-pose substitution or truth correction.
- The robot's native odometry publisher owns its TF transform. EKF/RF2O TF
  publication is disabled to avoid competing `odom` → base transforms.
- Invalid or stale feedback latches a stop. Hardware keeps explicit arming,
  receiver-timeout verification and independent emergency-stop requirements.

Configuration lives in each workspace's `config/localization.yaml`,
`config/ekf_localization.yaml` and `config/controller_hardware.yaml` under
`src/STA_controller`. RF2O exposes no trustworthy matching-quality score here;
coverage, geometry, motion-consistency and timing checks are conservative checks,
not proof that every scan match is correct.

## Simulation results — two completed examples

These values use **Gazebo ground truth**, aligned once to the odometry origin for
offline evaluation. Ground truth is not a controller or EKF input.

| Saved example | True tracking RMSE | Fused localization RMSE | Final true position error | Reference completed |
|---|---:|---:|---:|---|
| [Without blower](results/simulation/nominal) | 22.9 mm | 21.8 mm | 29.5 mm | Yes |
| [With blower](results/simulation/blower) | 54.2 mm | 24.4 mm | 31.2 mm | Yes |

The blower example applies an **uncalibrated equivalent 3.2 N** force at the
center of mass, in body −X, from tracking seconds **2–12**. True tracking RMSE is
**113.8 mm during forcing** and **21.1 mm afterward**, with a **197.5 mm peak**.
The saved evaluator records recovery under its 50 mm / 1 s confirmation criterion
and the final error is below 50 mm. This selected example does not imply that all
runs or stronger forces recover reliably.

| Without blower | With blower |
|---|---|
| ![Simulation without blower](results/simulation/nominal/trajectory_comparison.png) | ![Simulation with blower](results/simulation/blower/trajectory_comparison.png) |

**Dashed white:** desired path. **Green:** fused estimated path. **Blue:** actual
Gazebo path. **Orange:** blower-active segment. Blue-to-white separation is true
tracking error; green-to-blue separation is localization error.

The same two simulation runs also include the saved encoder/RF2O diagnostics:
[blower localization-error comparison](results/simulation/blower/localization_errors.png),
[blower velocity/slip comparison](results/simulation/blower/velocity_slip.png),
[nominal localization errors](results/simulation/nominal/localization_errors.png), and
[nominal velocity/slip](results/simulation/nominal/velocity_slip.png).
These are additional views of the selected runs, not additional experiments.

## Hardware results — two completed examples

These are recorded robot trials, not simulations. **All hardware errors below
are relative to the fused estimate.** No motion-capture or other independent
position ground truth was recorded, so they are not measured true tracking or
localization accuracy.

| Saved example | Estimated tracking RMSE | Estimated final error | Reference completed |
|---|---:|---:|---|
| [Nominal-like run](results/hardware/nominal) | 14.4 mm | 20.1 mm | Yes |
| [Disturbed run / likely manual blower](results/hardware/disturbed) | 65.3 mm | 22.5 mm | Yes |

The nominal trace is smooth and follows the complete figure-eight. The disturbed
trace contains a clear excursion in the upper-left loop, then returns toward the
reference and completes. The selected run IDs are `hardware_20261208_170128` and
`hardware_20261208_171001`. The user recalls the latest run as a blower trial, but
**blower state, force and timing were not instrumented**. These condition labels
are inferred from that recollection and the inspected plots/CSVs; the plot alone
cannot establish the physical cause of the excursion or true physical recovery.

| Nominal-like run | Disturbed run |
|---|---|
| ![Hardware nominal estimated trajectory](results/hardware/nominal/trajectory_comparison.png) | ![Hardware disturbed estimated trajectory](results/hardware/disturbed/trajectory_comparison.png) |

Exactly **four curated run folders** are included. Each contains the original
CSV, metrics/status and trajectory image, a portable configuration snapshot and
source provenance. [The selection manifest](results/manifest.json) records the
original run IDs and artifact hashes. Failed, interrupted and redundant runs are
not included in this repository; they were archived locally during cleanup.
These examples are not aggregate test statistics or a blanket hardware-readiness claim.

## Launching and visualization

- **Run Gazebo, change blower force, or inspect simulation truth:**
  [simulation launch commands](Sensor-based-Control_SIM/README.md).
- **Start native localization, perform disarmed checks, calibrate, arm tracking,
  select gains and export results:** [hardware launch commands](Sensor_based_Control_HARDWARE/README.md).
- **See the method in RViz:** the hardware dashboard shows the live sensor →
  RF2O/slip/EKF → STA pipeline, source rates, uncertainty, velocity disagreement
  and actual wheel-input covariance. The same read-only dashboard is available
  in simulation with `use_sim_time:=true`. Both launch READMEs give Terminal 3 commands.

![Read-only method-dashboard layout](assets/method_dashboard_preview.png)

*UI illustration from a separate saved recording (`20261207_201035`), not an
additional benchmark case. The left panel includes encoder and RF2O paths; the
right panels show their speed agreement and the recorded wheel covariance.
A missing raw-scan recording is shown as “Waiting for data”, not fabricated.*

The dashboard publishes visualization markers only. It does not publish velocity
commands, tune gains, reset localization or start the robot. Physical-scene RViz
remains separate from the method dashboard; hardware views contain no Gazebo truth.

## License and upstream code

The original STA package declares Apache-2.0; see [LICENSE](LICENSE). Vendored
**MAPIRlab RF2O** retains its own **GPL-3.0** license, notices and upstream README
inside each workspace. The upstream revision is recorded in `UPSTREAM_REVISION`.
The EKF is supplied by the external `robot_localization` package. Third-party
licenses are retained and are not replaced by this repository's license.
