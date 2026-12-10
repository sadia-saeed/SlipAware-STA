# STA Controller — Mathematical Model and Control Design

This document explains the existing trajectory-tracking controller and its
mapping to the TurtleBot3 implementation. It does not introduce a new controller.

**Verification scope.** The 2022 journal citation and abstract were checked.
Its full PDF was unavailable. The equations below were checked against the
Python implementation and the authors' openly available 2021 conference paper
[2, Eqs. (1)–(7)]. That precursor verifies the lateral function and its parameter
conditions; it is not presented as a review of the complete 2022 journal text.
Journal-specific equation numbering and theorem conditions remain unverified.

## 1. Research Background

Rochel, Ríos, Mera and Dzul [1] study trajectory tracking for an uncertain
unicycle mobile robot. The nonholonomic rolling model permits forward motion
and rotation, but no independently commanded sideways motion. Uncertain
execution of linear and angular velocities therefore affects a coupled
tracking problem.

Their controller applies the established Super-Twisting Algorithm (STA);
the authors did not invent STA. Compared with directly switching first-order
sliding-mode inputs, an ideal STA correction is continuous even though its
internal state derivative switches. This motivates reduced chattering, not a
claim that sampled hardware commands are free of oscillation. The published
abstract reports asymptotic tracking-error convergence under its design
conditions, with gain synthesis using linear matrix inequalities.

## 2. Robot Mathematical Model

Let $(x,y)$ denote the planar position of the robot's axle midpoint and
$\theta$ its heading. The nominal unicycle kinematics are

$$
\dot{x}=v\cos\theta,\qquad
\dot{y}=v\sin\theta,\qquad
\dot{\theta}=\omega.
$$

Here $v$ is forward velocity in metres per second and $\omega$ is angular
velocity in radians per second. The nonholonomic constraint rules out an
independent lateral velocity input.

The perturbed kinematic formulation is

$$
\dot{x}=(1+d_1(t))v\cos\theta,\qquad
\dot{y}=(1+d_1(t))v\sin\theta,\qquad
\dot{\theta}=(1+d_2(t))\omega.
$$

The dimensionless disturbances $d_1$ and $d_2$ represent uncertainty in velocity
execution. Setting both to zero recovers the nominal model. The accessible
precursor assumes bounded, Lipschitz perturbations with $1+d_i(t)>0$, together
with bounds on velocities and their rates [2].

A physical blower force in Gazebo acts through mechanical dynamics, wheel
contact and friction. It is measured in newtons and is **not** $d_1$ or $d_2$.
The kinematic model alone supplies no calibrated force-to-disturbance mapping;
lateral sliding, tilt and loss of traction need not satisfy this model.

## 3. Controller Inputs and Outputs

The reference supplies

$$
x_d,\ y_d,\ \theta_d,\ v_d,\ \omega_d,
$$

with the kinematic consistency relations
$\dot{x}_d=v_d\cos\theta_d$, $\dot{y}_d=v_d\sin\theta_d$ and
$\dot{\theta}_d=\omega_d$.

Feedback supplies the estimated pose $(x,y,\theta)$ in the same coordinate
frame. These symbols denote controller feedback, not privileged world pose.
The configured hardware profile receives this pose from
`/localization/fused_odom`.

The controller returns $(v,\omega)$. These are **velocity-level commands**;
the robot's lower-level drive system implements them. They are not wheel
torques, motor currents or direct blower compensation forces.

## 4. Body-Frame Tracking Errors

The desired position relative to the robot is rotated into the robot frame:

$$
\begin{aligned}
e_1&=(x_d-x)\cos\theta+(y_d-y)\sin\theta,\\
e_2&=-(x_d-x)\sin\theta+(y_d-y)\cos\theta,\\
e_3&=\theta_d-\theta.
\end{aligned}
$$

The errors are longitudinal displacement $e_1$, lateral displacement $e_2$,
and heading difference $e_3$. Positive $e_1$ places the reference ahead of the
robot; positive $e_2$ places it to the robot's left.

`tracking_errors(pose, reference)` implements these expressions.
`wrap_angle` represents the heading difference with
$\operatorname{atan2}(\sin e_3,\cos e_3)$, avoiding a numerical $2\pi$ jump in
the represented error. This principal-angle convention is an implementation
detail; it does not establish a global heading-convergence guarantee.

## 5. Sliding Surface Design

The two sliding variables are

$$
\sigma_1=e_1,\qquad
\sigma_2=e_3-\arcsin(f(e_2)).
$$

The lateral function verified in the precursor [2, Eq. (7)] and the code is

$$
f(e_2)=
\begin{cases}
-\min\{\delta_1/|e_2|,\delta_2\}\,e_2,&e_2\ne0,\\
0,&e_2=0,
\end{cases}
\qquad 0<\delta_1<1,\quad \delta_2>0.
$$

Equivalently,

$$
f(e_2)=
\begin{cases}
-\delta_2e_2,&|e_2|\le\delta_1/\delta_2,\\
-\delta_1\operatorname{sgn}(e_2),&|e_2|>\delta_1/\delta_2.
\end{cases}
$$

Thus $|f(e_2)|\le\delta_1<1$, so the principal $\arcsin$ remains well-defined.
The explicit value at zero avoids evaluating $1/|e_2|$ there. In the code,
`lateral_function(e2, delta1, delta2)` computes the equivalent expression

$$
f(e_2)=-\operatorname{clip}(\delta_2e_2,-\delta_1,\delta_1).
$$

A unicycle has three tracking errors but only two independent velocity
controls. Coupling lateral displacement with heading in $\sigma_2$ lets
steering address lateral error rather than demanding a nonexistent sideways
actuator. The stated $\delta$ conditions define this function's admissible
range; they do not replace the remaining stability-design conditions.

## 6. Super-Twisting Control Law

For each channel $i\in\{1,2\}$,

$$
u_i=-k_{i1}|\sigma_i|^{1/2}\operatorname{sgn}(\sigma_i)+z_i,
\qquad
\dot z_i=-k_{i2}\operatorname{sgn}(\sigma_i).
$$

The gains $k_{i1},k_{i2}$ are strictly positive. The square-root term reacts to
the sliding variable, while $z_i$ is an internal integral correction state.
It is not an EKF state or an independently measured disturbance.

The implementation names are:

| Channel | Square-root gain | Integral gain | Internal state |
|---|---|---|---|
| Longitudinal, $\sigma_1$ | `k11` | `k12` | `z1` |
| Coupled heading/lateral, $\sigma_2$ | `k21` | `k22` | `z2` |

`SuperTwisting.update` uses forward Euler with a positive measured interval
$\Delta t_k$. It first computes $u_i[k]$ using the existing state $z_i[k]$,
then stores

$$
z_i[k+1]=z_i[k]-k_{i2}\operatorname{sgn}(\sigma_i[k])\Delta t_k.
$$

The source uses `sign(0)=0` and initializes both states to zero in
`SuperTwisting.reset`. Its optional `integrate_longitudinal=False` argument
holds `z1`; it does not alter the angular-state update. Both states integrate
in the normal STA tracking branch.

For continuous sliding variables, the ideal square-root term is continuous
at zero and integrating the switching term produces a continuous state.
This explains the ideal continuous correction signal. Disturbance rejection
and convergence remain conditional on the modeled uncertainty, reference
regularity and appropriate gains; positivity alone is not a stability proof.

## 7. Final Velocity Commands

The correction inputs are converted to raw velocity commands by

$$
v=v_d\cos(e_3)-u_1,\qquad
\omega=\omega_d-u_2.
$$

These signs match `SuperTwisting.update` and the definitions
$u_1=-v+v_d\cos(e_3)$, $u_2=\omega_d-\omega$ in the precursor [2].
No extra lateral feedforward term is added to these implemented equations.

The ROS wrapper applies platform constraints before publication.
`TurtleBotController._publish` puts the final linear command in
`linear.x` and angular command in `angular.z`. The configured
`/cmd_vel` interface uses `geometry_msgs/msg/Twist`; message transport and
actuator limiting are separate from the raw mathematical law.

## 8. Mapping to Our TurtleBot3 Implementation

The following names were verified directly in the existing source:

| Mathematical or practical component | Existing implementation |
|---|---|
| Analytic figure-eight reference and its derivatives | `FigureEight.sample` in [trajectory.py](../Sensor_based_Control_HARDWARE/src/STA_controller/sta_controller/trajectory.py); `FigureEight.align` supplies rigid frame alignment. |
| Body-frame errors and bounded heading representation | `tracking_errors` and `wrap_angle` in [super_twisting.py](../Sensor_based_Control_HARDWARE/src/STA_controller/sta_controller/super_twisting.py). |
| Bounded lateral function | `lateral_function` in `super_twisting.py`. |
| Sliding surfaces, STA corrections, integral-state advance and raw velocity commands | `SuperTwisting.update` in `super_twisting.py`. |
| Pose reception and normal tracking orchestration | `TurtleBotController._odometry` and `TurtleBotController._control_impl` in [turtlebot3_controller.py](../Sensor_based_Control_HARDWARE/src/STA_controller/sta_controller/turtlebot3_controller.py). |
| Velocity/wheel-speed envelope and acceleration limits | `limit_command` and `TurtleBotController._limited_publish`. |
| Feedback freshness, watchdog and stop publication | `TurtleBotController._check_feedback`, `_watchdog_impl`, `_fault` and `_publish`. |

The [hardware controller profile](../Sensor_based_Control_HARDWARE/src/STA_controller/config/controller_hardware.yaml)
selects `/localization/fused_odom` as `odom_topic`. This selection is a
configuration choice; the generic node's default is `/odom`. The core
`SuperTwisting` class takes a pose and reference and has no RF2O, EKF or
Gazebo dependency.

Start-pose acquisition, reference ramping and configured recovery/rejoining
are existing supervisory behavior around the STA branch. Inspection of
`_control_impl` shows that recovery/rejoining commands can bypass the raw
STA update. Consequently, this document distinguishes the original tracking
law from the complete robot execution pipeline.

## 9. Assumptions and Practical Limitations

- The paper's stability result requires its specified hypotheses and gain
  conditions. The accessible precursor includes forward-speed and disturbance
  regularity assumptions. Stopping, reversing, saturation and digital
  sampling must not be assumed to inherit that proof automatically.
- Reference and pose must share a frame and consistent timestamps. Pose bias,
  delay or discontinuities directly corrupt the errors supplied to STA.
- Physical wheel slip can make encoder displacement differ from robot motion.
  The later RF2O + Adaptive EKF extension improves pose feedback by combining
  validated sensor measurements and reducing wheel confidence during detected
  disagreement. It does not change the original STA equations or guarantee
  accurate localization in every scene.
- Wheel traction, motor authority, velocity and acceleration limits remain
  active. The published command may differ from the raw STA output. Neither
  a kinematic robustness result nor an EKF can remove those physical limits.
- Sampled switching, quantization and sensing noise can still produce
  oscillation. The existing safety wrapper handles invalid or stale feedback
  separately from the mathematical tracking law.

## 10. References

1. Rochel, P., Ríos, H., Mera, M., & Dzul, A. (2022).
   *Trajectory tracking for uncertain Unicycle Mobile Robots: A Super-Twisting
   approach.* **Control Engineering Practice, 122**, 105078.
   [DOI and publisher record](https://doi.org/10.1016/j.conengprac.2022.105078).
2. Rochel, P., Ríos, H., & Mera, M. (2021).
   *A Super-Twisting-based Controller for Trajectory Tracking of Perturbed
   Unicycle Mobile Robots.* **Memorias del Congreso Nacional de Control
   Automático**, Guanajuato, Mexico, 13–15 October 2021.
   [Open conference paper](https://revistadigital.amca.mx/wp-content/uploads/2022/06/0009.pdf).
   Used to verify the accessible equations; distinct from the 2022 journal paper.
