"""DUB184 catalogue provenance and explicitly assumed target-force load cases.

The manufacturer's blowing-force rating is not a measurement on the robot.
No nozzle-distance or trigger-position conversion is inferred from that rating.
"""
from copy import deepcopy
import math


CATALOGUE = {
    'manufacturer': 'Makita', 'model': 'DUB184 18V LXT',
    'rated_blowing_force_n': 10.9, 'maximum_air_speed_mps': 52.1,
    'maximum_air_volume_m3_per_min': 13.0,
    'sources': [
        'https://www.makitauk.com/data/sr/productinfo/generated/dub184_2.pdf',
        'https://www.makita.co.nz/products/model/DUB184'],
    'checked_date': '2026-11-25',
}

# These specify the PUSH direction, not the location of the blower operator.
DIRECTIONS = {
    '+x': [1., 0., 0.], '-x': [-1., 0., 0.],
    '+y': [0., 1., 0.], '-y': [0., -1., 0.],
    '+x+y': [1., 1., 0.], '+x-y': [1., -1., 0.],
    '-x+y': [-1., 1., 0.], '-x-y': [-1., -1., 0.],
}
APPLICATIONS = {'com': [0., 0., 0.], 'chassis': [.05, 0., .03], 'upper': [.05, 0., .12]}


def override_load_case(settings, fraction=None, direction=None, frame=None, application=None,
                       force_n=None, force_start=None, force_duration=None, controller_mode=None):
    """Explicit CLI overrides; offsets are assumed lever arms relative to COM."""
    result = deepcopy(settings)
    if force_n is not None:
        if fraction is not None or result.get('blower_model', {}).get('measured_target_force_n') is not None:
            raise ValueError('force_n conflicts with a force fraction or measured target force')
        if not math.isfinite(force_n) or force_n < 0:
            raise ValueError('force_n must be finite and nonnegative')
        result['blower_model'].update(load_model='prescribed_point_force', prescribed_force_n=force_n)
    for key,value in (('start',force_start),('duration',force_duration)):
        if value is not None:
            if not math.isfinite(value) or value < 0 or (key=='duration' and value==0):
                raise ValueError('Force start must be nonnegative and duration positive')
            result['disturbance'][key]=value
    if any(v is not None for v in (force_n,force_start,force_duration)):
        result['disturbance']['continuous_until_finish']=False
    if controller_mode is not None:
        if controller_mode not in ('sta','moving_capture'):raise ValueError('Invalid controller_mode')
        result['controller_mode']=controller_mode
    if any(value is not None for value in (fraction, direction, frame, application)):
        if result.get('blower_model', {}).get('name') != 'makita_dub184':
            raise ValueError('Makita load overrides require a makita_dub184 configuration')
    if fraction is not None:
        if result['blower_model'].get('measured_target_force_n') is not None:
            raise ValueError('Remove measured_target_force_n before selecting a rating fraction')
        result['blower_model']['assumed_rated_force_fraction'] = fraction
        result['blower_model']['load_model'] = 'rated_point_force'
    if direction is not None:
        result['disturbance']['direction'] = list(DIRECTIONS[direction])
    if frame is not None:
        result['disturbance']['direction_frame'] = frame
    if application is not None:
        if result['blower_model'].get('load_model') == 'mesh_jet':
            result['blower_model']['jet']['aim_height_model_m'] = {'com': None, 'chassis': .10, 'upper': .17}[application]
        else:
            result['disturbance']['offset_from_com'] = list(APPLICATIONS[application])
    return result


def target_force_settings(settings):
    """Convert an assumed captured fraction, or a measured force, into a wrench.

    Fractions are sensitivity cases, NOT power settings or distance predictions.
    The 100% rating case is a stress case, not a certified target-force bound.
    """
    result = deepcopy(settings)
    model = result['blower_model']
    if model.get('name') != 'makita_dub184':
        raise ValueError('Unknown blower_model.name')
    measured = model.get('measured_target_force_n')
    kind = model.get('load_model', 'rated_point_force')
    if kind not in ('rated_point_force', 'mesh_jet', 'prescribed_point_force'):
        raise ValueError('Unknown blower load_model')
    fraction = model.get('assumed_rated_force_fraction', .1)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError('Assumed rated-force fraction must be in [0, 1]')
    if measured is not None and (not math.isfinite(measured) or measured < 0):
        raise ValueError('Measured target force must be finite and nonnegative')
    force = CATALOGUE['rated_blowing_force_n']*fraction if measured is None else measured
    b = result['disturbance']
    # Actual force in newtons. All moments come from the stated application
    # point r x F; none of the older artificial yaw-torque gust is retained.
    b.update(force=force, torque=[0., 0., 0.], boost_torque=[0., 0., 0.], boost_duration=0.)
    b['load_model'] = 'rated_point_force'
    basis = 'user_supplied_force_measurement' if measured is not None else 'unmeasured_assumed_capture_fraction'
    interpretation = 'Uniform prescribed force load case; not CFD, a distance law, or a hardware guarantee'
    if kind == 'prescribed_point_force':
        force=model.get('prescribed_force_n')
        if force is None or not math.isfinite(force) or force<0 or measured is not None:
            raise ValueError('Prescribed force must be finite/nonnegative and not a measured-force setting')
        b.update(force=force, load_model='prescribed_point_force')
        basis='numerical_prescribed_stress_load' if force>CATALOGUE['rated_blowing_force_n'] else 'numerical_prescribed_load'
        interpretation='Explicit numerical force; not a measured Makita output and not capped at its catalogue rating'
    if kind == 'mesh_jet' and measured is None:
        from .mesh_jet import validate_jet
        if abs(b['direction'][2]) > 1e-9:
            raise ValueError('The upright mesh-jet model requires a horizontal wind direction')
        force = CATALOGUE['rated_blowing_force_n']
        b.update(force=force, load_model='mesh_jet', jet=deepcopy(model['jet']))
        validate_jet(b['jet'], force)
        basis = 'uncalibrated_cad_interception_and_jet_drag'
        interpretation = 'Geometry-derived force from an assumed jet profile; not CFD or hardware calibration'
    result['blower_model'] = dict(model, catalogue=deepcopy(CATALOGUE),
        effective_target_force_n=None if b['load_model']=='mesh_jet' else force,
        source_momentum_n=CATALOGUE['rated_blowing_force_n'],
        force_basis=basis,
        hardware_equivalence_validated=False,
        interpretation=interpretation)
    return result
