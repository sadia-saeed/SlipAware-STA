import math
from dataclasses import replace

import pytest

from sta_controller.trajectory import FigureEight, Reference
from sta_controller.super_twisting import (
    SuperTwisting, lateral_function, limit_command, tracking_errors, wrap_angle)


def reference(x=0.0, y=0.0, theta=0.0, v=0.1, omega=0.2):
    return Reference(x, y, theta, v, omega, 0.0, 0.0, 0.0, 0.0)


def test_a_zero_errors_surfaces_and_feedforward():
    controller = SuperTwisting(0.25, 0.04, 0.8, 0.12)
    c = controller.update((1, 2, 0.3), reference(1, 2, 0.3), 0.01)
    assert (c.e1, c.e2, c.e3, c.sigma1, c.sigma2) == (0, 0, 0, 0, 0)
    assert (c.v, c.omega, c.z1_next, c.z2_next) == (0.1, 0.2, 0, 0)


@pytest.mark.parametrize('theta', [0, 0.7, math.pi/2, -math.pi])
@pytest.mark.parametrize('distance', [-1, 1])
def test_b_body_forward_error(theta, distance):
    ref = reference(distance*math.cos(theta), distance*math.sin(theta), theta)
    assert tracking_errors((0, 0, theta), ref) == pytest.approx((distance, 0, 0), abs=1e-12)


@pytest.mark.parametrize('theta', [0, 0.7, math.pi/2, -math.pi])
@pytest.mark.parametrize('distance', [-1, 1])
def test_c_body_lateral_error(theta, distance):
    ref = reference(-distance*math.sin(theta), distance*math.cos(theta), theta)
    assert tracking_errors((0, 0, theta), ref) == pytest.approx((0, distance, 0), abs=1e-12)


@pytest.mark.parametrize('actual,desired,error', [
    (math.pi-0.01, -math.pi+0.01, 0.02),
    (-math.pi+0.01, math.pi-0.01, -0.02), (0, 4*math.pi+0.1, 0.1)])
def test_d_angular_wrap(actual, desired, error):
    assert tracking_errors((0, 0, actual), reference(theta=desired))[2] == pytest.approx(error)
    assert -math.pi <= wrap_angle(desired-actual) <= math.pi


@pytest.mark.parametrize('e2,expected', [(0, 0), (0.1, -0.3), (-0.1, 0.3),
                                        (0.3, -0.9), (-0.3, 0.9), (10, -0.9), (-10, 0.9)])
def test_e_piecewise_function(e2, expected):
    assert lateral_function(e2, 0.9, 3) == pytest.approx(expected)


def test_e_boundary_continuity_and_second_surface():
    for boundary in (-0.3, 0.3):
        assert lateral_function(boundary-1e-10, 0.9, 3) == pytest.approx(
            lateral_function(boundary+1e-10, 0.9, 3), abs=1e-8)
    c = SuperTwisting(1, 2, 3, 4).update((0, 0, 0), reference(y=0.1), 0.01)
    assert c.sigma2 == pytest.approx(math.asin(0.3))
    assert c.omega > 0.2  # Left target commands a left turn.


def test_f_euler_state_persistence_and_zero_sign():
    controller = SuperTwisting(1, 2, 3, 4)
    c1 = controller.update((0, 0, 0), reference(x=1, theta=-0.2), 0.02)
    assert (c1.z1, c1.z2) == (0, 0)
    assert (c1.z1_next, c1.z2_next) == pytest.approx((-0.04, 0.08))
    c2 = controller.update((0, 0, 0), reference(x=1, theta=-0.2), 0.03)
    assert (c2.z1, c2.z2) == pytest.approx((-0.04, 0.08))
    assert (controller.z1, controller.z2) == pytest.approx((-0.10, 0.20))
    controller.update((0, 0, 0), reference(), 0.5)
    assert (controller.z1, controller.z2) == pytest.approx((-0.10, 0.20))


@pytest.mark.parametrize('t', [0, 0.5, 7.1, 19, 40, 78])
def test_g_analytic_reference_and_derivatives(t):
    a, b, w = 0.5, 0.4, 0.08
    trajectory = FigureEight(a, b, w)
    ref = trajectory.sample(t)
    dx, dy = -a*w*math.sin(w*t), 2*b*w*math.cos(2*w*t)
    ddx, ddy = -a*w*w*math.cos(w*t), -4*b*w*w*math.sin(2*w*t)
    assert (ref.x, ref.y) == pytest.approx((a*math.cos(w*t), b*math.sin(2*w*t)))
    assert ref.theta == pytest.approx(math.atan2(dy, dx))
    assert ref.v == pytest.approx(math.hypot(dx, dy))
    assert ref.omega == pytest.approx((dx*ddy-dy*ddx)/(dx*dx+dy*dy))
    h = 1e-4
    before, after = trajectory.sample(t-h), trajectory.sample(t+h)
    assert ((after.x-before.x)/(2*h), (after.y-before.y)/(2*h)) == pytest.approx((dx, dy), abs=1e-9)
    assert wrap_angle(after.theta-before.theta)/(2*h) == pytest.approx(ref.omega, abs=1e-8)


@pytest.mark.parametrize('theta', [0, 1.2, -math.pi+0.01])
def test_g_rigid_alignment_and_positive_speed(theta):
    trajectory = FigureEight()
    original = trajectory.sample(8)
    trajectory.align(2, -3, theta)
    start, later = trajectory.sample(0), trajectory.sample(8)
    assert (start.x, start.y, start.theta) == pytest.approx((2, -3, theta))
    assert (original.v, original.omega) == pytest.approx((later.v, later.omega))
    assert trajectory.minimum_speed > 0
    samples = [trajectory.sample(trajectory.period*i/10000).v for i in range(10001)]
    assert min(samples) >= trajectory.minimum_speed-1e-12
    assert min(samples) == pytest.approx(trajectory.minimum_speed, rel=1e-5)


def test_h_command_equations_use_same_update():
    controller = SuperTwisting(0.25, 0.04, 0.8, 0.12)
    ref = reference(0.02, -0.03, 0.1, 0.08, -0.3)
    c = controller.update((0, 0, 0), ref, 0.01)
    assert c.u1 == pytest.approx(-0.25*math.sqrt(0.02))
    assert c.v == pytest.approx(ref.v*math.cos(c.e3)-c.u1)
    assert c.omega == pytest.approx(ref.omega-c.u2)


def test_limits_preserve_wheel_envelope_and_acceleration():
    previous = (0.0, 0.0)
    for v, w in [(2, 10)]*100+[(-2, -10)]*100:
        cmd = limit_command(v, w, *previous, 0.01, 0.22, 2.84, 0.2, 1, 0.16, 0.22)
        assert abs(cmd.v) <= 0.22 and abs(cmd.omega) <= 2.84
        assert abs(cmd.v)+0.08*abs(cmd.omega) <= 0.22+1e-12
        assert abs(cmd.v-previous[0]) <= 0.002+1e-12
        assert abs(cmd.omega-previous[1]) <= 0.01+1e-12
        assert cmd.velocity_limited
        previous = (cmd.v, cmd.omega)


@pytest.mark.parametrize('dt', [0, -1, math.nan, math.inf])
def test_invalid_intervals_do_not_corrupt_state(dt):
    controller = SuperTwisting(1, 2, 3, 4)
    with pytest.raises(ValueError):
        controller.update((0, 0, 0), reference(x=1), dt)
    assert (controller.z1, controller.z2) == (0, 0)


@pytest.mark.parametrize('bad', [math.nan, math.inf])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        SuperTwisting(bad, 1, 1, 1)
    with pytest.raises(ValueError):
        FigureEight(frequency=bad)
    with pytest.raises(ValueError):
        SuperTwisting(1, 1, 1, 1).update((bad, 0, 0), reference(), 0.01)
    with pytest.raises(ValueError):
        SuperTwisting(1, 1, 1, 1).update((0, 0, 0), replace(reference(), v=bad), 0.01)
