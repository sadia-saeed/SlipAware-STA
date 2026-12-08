"""Rejoin the untravelled forward reference under measured disturbances.

Hardware blower recovery captures the curve while moving, then resumes tracking.
Fixed-pose returns remain available for separate controlled departure tests.
This supervisor neither controls the physical blower nor observes unmeasured slip.
"""
from dataclasses import replace
import math

from .super_twisting import wrap_angle
from .start_pose import ApproachCommand
from .recovery_pose import RecoveryPoseAcquisition
from .reference_timing import ReferenceTiming
from .path_rejoin import PathRejoin


class DisturbanceRecovery:
    def __init__(self, position_trigger=.08, heading_trigger=.35,
                 position_tolerance=.02, heading_tolerance=.08,
                 settle_time=.5, timeout=45., approach_options=None, ramp_time=0.0,
                 wait_time=3.0, timed_disturbance=False, timed_start=40.,
                 timed_end=42., timed_linear_velocity=.05, timed_angular_velocity=.4,
                 hold_on_pose_deviation=True, rejoin_on_pose_deviation=False,
                 restart_ramp_time=None, capture_options=None, rejoin_forward_distance=.03,
                 finish_position_tolerance=None):
        values = (position_trigger, heading_trigger, position_tolerance,
                  heading_tolerance, settle_time, timeout)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError('Recovery thresholds and times must be finite and positive')
        if not (position_tolerance < position_trigger and
                heading_tolerance < heading_trigger < math.pi and settle_time < timeout):
            raise ValueError('Recovery tolerances must be smaller than triggers; settle time must be shorter than timeout')
        if not math.isfinite(wait_time) or not 0 <= wait_time < timeout:
            raise ValueError('Recovery wait must be finite, nonnegative and shorter than timeout')
        if not math.isfinite(rejoin_forward_distance) or rejoin_forward_distance <= 0:
            raise ValueError('Forward rejoin distance must be finite and positive')
        if finish_position_tolerance is not None and (
                not math.isfinite(finish_position_tolerance) or finish_position_tolerance <= 0):
            raise ValueError('Final position tolerance must be finite and positive')
        if not all(math.isfinite(v) for v in
                   (timed_start, timed_end, timed_linear_velocity, timed_angular_velocity)):
            raise ValueError('Timed disturbance settings must be finite')
        if not 0 <= timed_start < timed_end or (timed_disturbance and timed_end-timed_start >= timeout):
            raise ValueError('Timed disturbance requires 0 <= start < end and duration shorter than recovery timeout')
        if timed_disturbance and timed_linear_velocity == timed_angular_velocity == 0:
            raise ValueError('Timed disturbance requires a nonzero motion command')
        self.timed_disturbance = timed_disturbance
        self.timed_start, self.timed_end = timed_start, timed_end
        self.timed_linear_velocity = timed_linear_velocity
        self.timed_angular_velocity = timed_angular_velocity
        self.timed_fired = False
        self.injecting = False
        self.hold_on_pose_deviation = hold_on_pose_deviation
        self.rejoin_on_pose_deviation = rejoin_on_pose_deviation
        self.forward_only = rejoin_on_pose_deviation and not hold_on_pose_deviation
        self.rejoin_forward_distance = rejoin_forward_distance
        self.completed_path_phase = 0.
        self.rejoin_phase_floor = 0.
        self.rejoining = False
        self.capture_options = capture_options or {}
        self.path_capture = None
        self.endpoint_capture = None
        self.tracking_error_events = []
        self.tracking_deviation = None
        self.tracking_in_band_seconds = 0.
        self.position_trigger, self.heading_trigger = position_trigger, heading_trigger
        self.position_tolerance, self.heading_tolerance = position_tolerance, heading_tolerance
        self.finish_position_tolerance = (position_tolerance if finish_position_tolerance is None
                                          else finish_position_tolerance)
        self.settle_time, self.timeout = settle_time, timeout
        self.wait_time = wait_time
        self.waiting = False
        self.wait_stopped_for = 0.
        self.paused_seconds = 0.
        self.reference_elapsed = 0.
        self.active = False
        self.complete = False
        self.settled_for = 0.
        self.held_reference = None
        self.events = []
        self.approach_options = approach_options or {}
        self.acquisition = None
        self.command = None
        self.timing = ReferenceTiming(ramp_time)
        self.restart_timing = ReferenceTiming(ramp_time if restart_ramp_time is None else restart_ramp_time)
        self.segment_timing = self.timing
        self.segment_start_phase = 0.
        self.segment_start_motion_time = 0.
        self.segment_start_at_rest = True

    def reset_wait(self):
        """Require a new continuous stopped interval after motion or a feedback gap."""
        self.wait_stopped_for = 0.
        if self.waiting:
            self.events[-1]['wait_started_elapsed'] = None
        self.tracking_in_band_seconds = 0.

    def add_feedback_pause(self, seconds):
        """Count lost-feedback time in recovery latency, never in confirmation."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Feedback pause must be finite and nonnegative')
        if self.tracking_deviation is not None:
            self.tracking_deviation['feedback_paused_seconds'] += seconds
        if self.endpoint_capture is not None:
            self.endpoint_capture.settled_for = 0.
        self.reset_wait()

    def _observe_tracking_error(self, elapsed, dt, position_error, heading_error, disturbed):
        """Record error excursions without altering STA, its state, or timing."""
        if self.tracking_deviation is None and disturbed:
            self.tracking_deviation = dict(
                reason='tracking_deviation', started_elapsed=elapsed,
                reference_elapsed=self.reference_elapsed, reference_held=False,
                wait_time_seconds=0., recovered=False,
                feedback_paused_seconds=0.,
                initial_position_error_m=position_error, initial_heading_error_rad=heading_error,
                peak_position_error_m=position_error, peak_heading_error_rad=heading_error)
            self.tracking_error_events.append(self.tracking_deviation)
            self.tracking_in_band_seconds = 0.
        event = self.tracking_deviation
        if event is None:
            return
        event['peak_position_error_m'] = max(event['peak_position_error_m'], position_error)
        event['peak_heading_error_rad'] = max(event['peak_heading_error_rad'], heading_error)
        in_band = (position_error <= self.position_tolerance and heading_error <= self.heading_tolerance)
        if in_band and 'first_entry_elapsed' not in event:
            event.update(first_entry_elapsed=elapsed,
                         first_entry_seconds=elapsed-event['started_elapsed']+event['feedback_paused_seconds'])
        self.tracking_in_band_seconds = self.tracking_in_band_seconds+dt if in_band else 0.
        if self.tracking_in_band_seconds >= self.settle_time:
            event.update(recovered=True, ended_elapsed=elapsed,
                         reference_elapsed_end=self.reference_elapsed,
                         recovery_seconds=elapsed-event['started_elapsed']+event['feedback_paused_seconds'],
                         final_position_error_m=position_error, final_heading_error_rad=heading_error)
            self.tracking_deviation = None
            self.tracking_in_band_seconds = 0.

    def recovery_metrics(self):
        events = [e for e in self.tracking_error_events if e.get('control_mode') == 'moving_path_capture']
        recovered = [e for e in events if e['recovered']]
        times = [e['recovery_seconds'] for e in recovered]
        return dict(detected=len(events), recovered=len(recovered),
                    unrecovered=len(events)-len(recovered),
                    mean_recovery_seconds=sum(times)/len(times) if times else None,
                    max_recovery_seconds=max(times) if times else None,
                    acceptance_position_m=self.position_tolerance,
                    acceptance_heading_rad=self.heading_tolerance,
                    confirmation_seconds=self.settle_time)

    def update(self, elapsed, dt, pose, trajectory, duration, stopped=False):
        if not all(math.isfinite(v) for v in (elapsed, dt, duration, *pose)) or elapsed < 0 or min(dt, duration) <= 0:
            raise ValueError('Recovery requires finite pose/time and positive dt/duration')
        holding = self.active
        self.command = None
        if holding:
            self.paused_seconds += dt
            reference = self.held_reference
        elif self.rejoining:
            self.reference_elapsed = trajectory.project_near(
                pose[0], pose[1], self.reference_elapsed, duration,
                min_phase=max(self.rejoin_phase_floor, self.reference_elapsed, self.completed_path_phase))
            reference = trajectory.sample(self.reference_elapsed)
        else:
            reference, self.reference_elapsed = self.segment_timing.sample(
                trajectory, elapsed-self.paused_seconds-self.segment_start_motion_time,
                duration, self.segment_start_phase, self.segment_start_at_rest)
        position_error = math.hypot(reference.x-pose[0], reference.y-pose[1])
        heading_error = abs(wrap_angle(reference.theta-pose[2]))
        projected_phase = self.reference_elapsed
        if self.rejoin_on_pose_deviation and not self.hold_on_pose_deviation and not holding:
            if not self.rejoining:
                projected_phase = trajectory.project_near(
                    pose[0], pose[1], self.reference_elapsed, duration,
                    min_phase=self.completed_path_phase)
            path_reference = trajectory.sample(projected_phase)
            # Rejoin decisions depend on distance from the curve, rather than
            # time lag along it. A robot already on the curve needs no rejoin.
            position_error = math.hypot(path_reference.x-pose[0], path_reference.y-pose[1])
            heading_error = abs(wrap_angle(path_reference.theta-pose[2]))
            if position_error <= self.position_trigger and heading_error <= self.heading_trigger:
                self.completed_path_phase = max(self.completed_path_phase, projected_phase)
        disturbed = (position_error >= self.position_trigger or heading_error >= self.heading_trigger)
        pose_hold = disturbed and self.hold_on_pose_deviation
        at_end = self.reference_elapsed >= duration and not self.rejoining
        observation_done = False
        if (self.rejoin_on_pose_deviation and not self.hold_on_pose_deviation and
                not holding and not self.rejoining and disturbed):
            self._observe_tracking_error(elapsed, dt, position_error, heading_error, True)
            self.rejoining = True
            self.path_capture = PathRejoin(**self.capture_options)
            self.endpoint_capture = None
            self.tracking_deviation.update(
                control_mode='moving_path_capture', departure_reference_elapsed=self.reference_elapsed,
                position_error_source='distance_to_forward_reference_path',
                path_progress_at_departure=self.completed_path_phase,
                rejoin_direction='forward_only')
            departure = max(self.reference_elapsed, self.completed_path_phase)
            self.rejoin_phase_floor = min(duration, departure+self.rejoin_forward_distance/trajectory.sample(departure).v)
            self.reference_elapsed = trajectory.project_near(
                pose[0], pose[1], departure, duration, min_phase=self.rejoin_phase_floor)
            self.tracking_deviation.update(
                minimum_rejoin_reference_elapsed=self.rejoin_phase_floor,
                first_target_reference_elapsed=self.reference_elapsed)
            reference = trajectory.sample(self.reference_elapsed)
            position_error = math.hypot(reference.x-pose[0], reference.y-pose[1])
            heading_error = abs(wrap_angle(reference.theta-pose[2]))
            at_end = False
            observation_done = True
        timed_due = (self.timed_disturbance and not self.timed_fired and
                     self.reference_elapsed >= self.timed_start and not at_end)
        # Finish an active path rejoin before starting a coded departure.
        # Legacy pose holds also take priority over the timed command.
        inject = timed_due and not pose_hold and not self.rejoining
        if not self.hold_on_pose_deviation and not holding:
            if not at_end and not inject:
                if not observation_done:
                    self._observe_tracking_error(elapsed, dt, position_error, heading_error, disturbed)
                if self.rejoining and self.tracking_deviation is None:
                    self.rejoining = False
                    self.tracking_error_events[-1].update(
                        rejoined_reference_elapsed=self.reference_elapsed,
                        rejoined_reference_pose=[reference.x, reference.y, reference.theta])
                    self.segment_start_phase = self.reference_elapsed
                    self.segment_start_motion_time = elapsed-self.paused_seconds
                    self.segment_start_at_rest = False
                    self.segment_timing = self.timing
                    self.completed_path_phase = max(self.completed_path_phase, self.reference_elapsed)
            elif self.tracking_deviation is not None:
                self.tracking_deviation.update(
                    ended_elapsed=elapsed, reference_elapsed_end=self.reference_elapsed,
                    monitoring_ended_by='timed_command_disturbance' if inject else 'trajectory_end')
                self.tracking_deviation = None
                self.tracking_in_band_seconds = 0.
                self.rejoining = False
        if self.rejoining:
            event = self.tracking_deviation
            if elapsed-event['started_elapsed']+event['feedback_paused_seconds'] >= self.timeout:
                event['failure_reason'] = 'path_capture_timeout'
                raise TimeoutError('Path rejoining timed out; stop the blower and inspect the robot')
            terminal_window = .15/trajectory.sample(duration).v
            if self.reference_elapsed >= max(0., duration-terminal_window):
                # Approach the still-untravelled endpoint early enough to
                # brake, rather than overshooting it then turning back.
                if self.endpoint_capture is None:
                    event['terminal_capture_started_reference_elapsed'] = self.reference_elapsed
                    self.reference_elapsed = duration
                    reference = trajectory.sample(duration)
                    self.endpoint_capture = RecoveryPoseAcquisition(
                        reference.x, reference.y, reference.theta,
                        self.position_tolerance, self.heading_tolerance,
                        settle_time=self.settle_time, allow_reverse=False, **self.approach_options)
                    event['endpoint_capture'] = True
                self.command = self.endpoint_capture.update(pose, dt, stopped)
            else:
                self.command = self.path_capture.update(pose, reference, dt)
        at_end = self.reference_elapsed >= duration and not self.rejoining
        if not holding and (pose_hold or at_end or inject):
            self.active = True
            self.injecting = inject
            if inject:
                self.timed_fired = True
            self.waiting = pose_hold and self.wait_time > 0
            self.wait_stopped_for = 0.
            self.settled_for = 0.
            self.held_reference = reference
            acceptance = (self.finish_position_tolerance if at_end and not pose_hold and not inject
                          else self.position_tolerance)
            self.acquisition = RecoveryPoseAcquisition(
                reference.x, reference.y, reference.theta,
                acceptance, self.heading_tolerance,
                settle_time=self.settle_time, allow_reverse=not self.forward_only, **self.approach_options)
            self.events.append(dict(
                reason=('timed_command_disturbance' if inject else
                        'pose_deviation' if pose_hold else 'finish_alignment'),
                started_elapsed=elapsed, reference_elapsed=self.reference_elapsed,
                target_pose=[reference.x, reference.y, reference.theta],
                initial_position_error_m=position_error, initial_heading_error_rad=heading_error,
                peak_position_error_m=position_error, peak_heading_error_rad=heading_error,
                wait_time_seconds=self.wait_time if pose_hold else 0.,
                wait_started_elapsed=None, wait_ended_elapsed=None,
                acceptance_position_m=acceptance,
                recovered=False))
            if inject:
                self.events[-1].update(
                    scheduled_start_reference_seconds=self.timed_start,
                    scheduled_end_reference_seconds=self.timed_end,
                    injection_duration_seconds=self.timed_end-self.timed_start,
                    requested_linear_velocity=self.timed_linear_velocity,
                    requested_angular_velocity=self.timed_angular_velocity,
                    injection_ended_elapsed=None)
        if self.active:
            event = self.events[-1]
            event['peak_position_error_m'] = max(event['peak_position_error_m'], position_error)
            event['peak_heading_error_rad'] = max(event['peak_heading_error_rad'], heading_error)
            if elapsed-event['started_elapsed'] >= self.timeout:
                raise TimeoutError('Disturbance recovery timed out; stop the blower and inspect the robot')
            if self.injecting:
                # ROS epoch timestamps lose sub-microsecond precision when
                # converted to float seconds. Avoid an extra command tick at
                # an otherwise exact interval boundary.
                if elapsed-event['started_elapsed']+min(1e-5, dt*.001) < self.timed_end-self.timed_start:
                    self.command = ApproachCommand(
                        self.timed_linear_velocity, self.timed_angular_velocity,
                        'timed_disturbance', position_error,
                        wrap_angle(reference.theta-pose[2]))
                    return replace(reference, v=0., omega=0., dx=0., dy=0., ddx=0., ddy=0.)
                self.injecting = False
                event['injection_ended_elapsed'] = elapsed
            if self.waiting:
                if not stopped:
                    self.reset_wait()
                elif event['wait_started_elapsed'] is None:
                    # Start at this sample; the preceding dt may include motion.
                    event['wait_started_elapsed'] = elapsed
                else:
                    self.wait_stopped_for += dt
                if self.wait_stopped_for+1e-12 >= self.wait_time:
                    self.waiting = False
                    event['wait_ended_elapsed'] = elapsed
                else:
                    self.command = ApproachCommand(
                        0., 0., 'wait_disturbance', position_error,
                        wrap_angle(reference.theta-pose[2]))
            if self.command is None:
                self.command = self.acquisition.update(pose, dt, stopped)
            self.settled_for = self.acquisition.settled_for
            if self.command.ready:
                event.update(recovered=True, ended_elapsed=elapsed,
                             recovery_seconds=elapsed-event['started_elapsed'],
                             final_position_error_m=position_error,
                             final_heading_error_rad=heading_error)
                self.active = False
                self.complete = at_end
                if not at_end:
                    # Restart from rest at the held point. A full-speed release
                    # creates acceleration lag that can retrigger small thresholds.
                    self.segment_start_phase = self.reference_elapsed
                    self.segment_start_motion_time = elapsed-self.paused_seconds
                    self.segment_start_at_rest = True
                    self.segment_timing = self.restart_timing
            # The whole release interval belongs to the stationary reference.
            return replace(reference, v=0., omega=0., dx=0., dy=0., ddx=0., ddy=0.)
        return reference
