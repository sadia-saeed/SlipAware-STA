"""Simulation-only model variants and reproducible scenario construction.

No function in this module changes the STA or reference kinematics. Physical
priors are explicitly recorded in config/domain_randomization.yaml and the handoff.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import yaml

GAIN_NAMES = ('k11', 'k12', 'k21', 'k22')
BASELINE_GAINS = dict(zip(GAIN_NAMES, (0.12, 0.01, 0.4, 0.03)))
RADIUS = 0.033
SEPARATION = 0.160


def read_config(package_path):
    return yaml.safe_load((Path(package_path)/'config/domain_randomization.yaml').read_text())


def scenario(config, name, seed=1000, changes=None):
    physical = deepcopy(config['nominal'])
    for key, value in (changes or {}).items():
        if key == 'blower':
            physical['blower'].update(value)
        else:
            if key not in physical:
                raise ValueError(f'Unknown physical parameter {key}')
            physical[key] = value
    return {'id': name, 'seed': int(seed), 'physical': physical,
            'duration': config['simulation']['duration'], 'gains': dict(BASELINE_GAINS),
            'trajectory': {'amplitude_x': 0.5, 'amplitude_y': 0.5, 'frequency': 0.08}}


def randomized_scenario(config, seed, prefix='random'):
    rng = random.Random(seed)
    changes = {key: rng.uniform(*spec['range'])
               for key, spec in config['robot_uncertainty'].items() if spec['enabled']}
    return scenario(config, f'{prefix}_{seed}', seed, changes)


def controlled_scenarios(config):
    definitions = [
        ('nominal', {}), ('mass_high', {'mass_scale': 1.15}),
        ('friction_low', {'friction': 0.35}), ('friction_high', {'friction': 1.0}),
        ('radius_mismatch', {'radius_scale': 1.03}),
        ('separation_mismatch', {'separation_scale': 1.05}),
        ('slow_motor', {'motor_tau_v': 0.18, 'motor_tau_w': 0.22}),
        ('command_latency', {'command_latency': 0.08}),
        ('noisy_odometry', {'encoder_increment_noise': 0.0015}),
        ('delayed_odometry', {'odometry_delay': 0.10}),
        ('lateral_slip', {'slip1': 0.004, 'slip2': 0.008}),
        ('combined', {'mass_scale': 1.10, 'friction': 0.45, 'radius_scale': 0.98,
                      'separation_scale': 1.03, 'motor_tau_v': 0.14, 'motor_tau_w': 0.18,
                      'command_latency': 0.06, 'odometry_delay': 0.07,
                      'encoder_increment_noise': 0.001, 'slip1': 0.002, 'slip2': 0.004}),
    ]
    return [scenario(config, name, 1100+i, changes) for i, (name, changes) in enumerate(definitions)]


def set_text(root, path, value):
    node = root
    for part in path.split('/'):
        child = node.find(part)
        if child is None:
            child = ET.SubElement(node, part)
        node = child
    node.text = str(value)


def cylinder_inertia(mass, radius, length):
    return (mass*(3*radius*radius+length*length)/12,)*2+(mass*radius*radius/2,)


def set_inertia(inertial, diagonal):
    for key, value in zip(('ixx', 'iyy', 'izz'), diagonal):
        set_text(inertial, f'inertia/{key}', f'{value:.14g}')
    for key in ('ixy', 'ixz', 'iyz'):
        set_text(inertial, f'inertia/{key}', 0.0)


def generate_model(original, destination, parameters):
    """Copy existing SDF, revise only the copied physical model and interfaces."""
    tree = ET.parse(original)
    model = tree.getroot().find('model')
    p = parameters
    for key in ('mass_scale', 'radius_scale', 'separation_scale', 'wheel_torque', 'wheel_acceleration', 'encoder_ticks'):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('friction', 'slip1', 'slip2', 'motor_tau_v', 'motor_tau_w', 'command_latency',
                'odometry_delay', 'encoder_increment_noise', 'contact_kd'):
        if not math.isfinite(p[key]) or p[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if p['controller_feedback'] != 'encoder':
        raise ValueError('Phase 2 realistic trials require encoder feedback')
    if p.get('odometry_mode') == 'wheel_imu' and not p.get('imu_enabled', False):
        raise ValueError('wheel_imu requires the simulated IMU sensor')
    for key in ('imu_yaw_noise', 'imu_gyro_noise'):
        if not math.isfinite(p.get(key, 0)) or p.get(key, 0) < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    for link in model.findall('link'):
        # Sensors are unused by STA. Keep their bodies, collisions and mass,
        # disabling only simulation sensor computation in Phase 2 variants.
        for sensor in list(link.findall('sensor')):
            if sensor.get('type') == 'imu' and p.get('imu_enabled', False):
                set_text(sensor, 'update_rate', 200)
                plugin = sensor.find('plugin')
                set_text(plugin, 'ros/remapping', '~/out:=/imu')
                set_text(plugin, 'frame_name', 'imu_link')
                set_text(plugin, 'initial_orientation_as_reference', 'false')
                for axis in ('x', 'y', 'z'):
                    set_text(sensor, f'imu/angular_velocity/{axis}/noise/stddev', p.get('imu_gyro_noise', 0.0002))
            elif sensor.get('type')=='ray' and p.get('lidar_enabled',False):
                set_text(sensor,'update_rate',p.get('lidar_update_rate',5.))
                set_text(sensor,'visualize','false')
                set_text(sensor,'ray/noise/stddev',p.get('lidar_noise_stddev',.01))
                set_text(sensor,'plugin/ros/remapping','~/out:=/scan')
                set_text(sensor,'plugin/frame_name','base_scan')
            else:
                link.remove(sensor)
        inertial = link.find('inertial')
        if inertial is None:
            if not p['revised_inertia']:
                continue
            # Runtime GetLinkProperties confirmed that absent inertials become
            # 1 kg / 1 kg m^2 in Gazebo. Use explicit small proxy/payload masses.
            inertial = ET.SubElement(link, 'inertial')
            set_text(inertial, 'mass', 0.001 if link.get('name') == 'base_footprint' else 0.002)
            if link.get('name') == 'imu_link':
                set_text(inertial, 'pose', '-0.032 0 0.068 0 0 0')
        mass = float(inertial.findtext('mass'))*p['mass_scale']
        set_text(inertial, 'mass', mass)
        name = link.get('name')
        if p['revised_inertia']:
            if name == 'base_link':
                # Existing collision is a 0.14 m cube; COM pose is preserved.
                set_inertia(inertial, (mass*0.14**2/6,)*3)
            elif name.startswith('wheel_'):
                set_inertia(inertial, cylinder_inertia(mass, RADIUS*p['radius_scale'], 0.018))
            elif name == 'base_scan':
                set_inertia(inertial, cylinder_inertia(mass, 0.0508, 0.055))
            elif name == 'caster_back_link':
                set_inertia(inertial, (0.4*mass*0.005**2,)*3)
            elif name == 'base_footprint':
                set_inertia(inertial, (1e-6*p['mass_scale'],)*3)
            elif name == 'imu_link':
                set_inertia(inertial, (mass*0.02**2/6,)*3)
        elif p['mass_scale'] != 1:
            for key in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz'):
                el = inertial.find(f'inertia/{key}')
                if el is not None:
                    el.text = str(float(el.text)*p['mass_scale'])
        if name.startswith('wheel_'):
            for part in (inertial, *link.findall('collision'), *link.findall('visual')):
                pose = part.find('pose')
                if pose is not None:
                    coordinates = [float(v) for v in pose.text.split()]
                    coordinates[1] *= p['separation_scale']
                    # The tire STL already has its axle along local Y;
                    # primitive cylinder collisions/inertials need rotation.
                    if part.find('geometry/mesh') is None:
                        coordinates[3] = p['wheel_axis_roll']
                    pose.text = ' '.join(str(v) for v in coordinates)
                cylinder = part.find('geometry/cylinder')
                if cylinder is not None:
                    set_text(cylinder, 'radius', RADIUS*p['radius_scale'])
            # The tire STL's radial dimensions are local X/Z, axle local Y.
            for visual in link.findall('visual'):
                mesh = visual.find('geometry/mesh')
                if mesh is not None:
                    scale = [float(v) for v in mesh.findtext('scale', '1 1 1').split()]
                    scale[0] *= p['radius_scale']; scale[2] *= p['radius_scale']
                    set_text(mesh, 'scale', ' '.join(map(str, scale)))
            for collision in link.findall('collision'):
                for key, value in [('mu', p['friction']), ('mu2', p['friction']),
                                   ('slip1', p['slip1']), ('slip2', p['slip2'])]:
                    set_text(collision, 'surface/friction/ode/'+key, value)
                set_text(collision, 'surface/contact/ode/kd', p['contact_kd'])
                set_text(collision, 'surface/contact/ode/min_depth', p['contact_min_depth'])
        if name == 'caster_back_link':
            for collision in link.findall('collision'):
                set_text(collision, 'surface/friction/ode/mu', 0.1)
                set_text(collision, 'surface/friction/ode/mu2', 0.1)
                set_text(collision, 'surface/contact/ode/kd', p['contact_kd'])
                set_text(collision, 'surface/contact/ode/min_depth', p['contact_min_depth'])
    for joint in model.findall('joint'):
        if joint.get('name', '').startswith('wheel_'):
            pose = joint.find('pose')
            values = [float(v) for v in pose.text.split()]
            values[1] *= p['separation_scale']
            values[3] = p['wheel_axis_roll']
            pose.text = ' '.join(map(str, values))
            set_text(joint, 'axis/limit/effort', p['wheel_torque'])
            set_text(joint, 'axis/limit/velocity', 0.22/RADIUS)
    for plugin in list(model.findall('plugin')):
        if plugin.get('filename') == 'libgazebo_ros_diff_drive.so':
            set_text(plugin, 'max_wheel_torque', p['wheel_torque'])
            set_text(plugin, 'max_wheel_acceleration', p['wheel_acceleration'])
            set_text(plugin, 'wheel_diameter', 2*RADIUS*p['radius_scale'])
            set_text(plugin, 'wheel_separation', SEPARATION*p['separation_scale'])
            # No hidden world-pose feedback or duplicate odom TF.
            set_text(plugin, 'publish_odom', 'false')
            set_text(plugin, 'publish_odom_tf', 'false')
            set_text(plugin, 'ros/remapping', 'cmd_vel:=/sim/drive_cmd')
        elif plugin.get('filename') == 'libgazebo_ros_joint_state_publisher.so':
            set_text(plugin, 'update_rate', 100)
        else:
            model.remove(plugin)
    truth = ET.SubElement(model, 'plugin', name='phase2_ground_truth', filename='libgazebo_ros_p3d.so')
    for key, value in [('ros/remapping', 'odom:=/sim/ground_truth'),
                       ('body_name', 'base_footprint'), ('frame_name', 'world'),
                       ('update_rate', 100), ('gaussian_noise', 0)]:
        set_text(truth, key, value)
    ET.indent(tree, space='  ')
    # Humble spawn_entity reads text and passes it to lxml as Unicode, which
    # rejects an XML encoding declaration. A declaration is unnecessary here.
    tree.write(destination, encoding='unicode', xml_declaration=False)
    return hashlib.sha256(Path(destination).read_bytes()).hexdigest()


def generate_world(original, destination, real_time_factor, constraint_cfm=1e-9, contact_surface_layer=5e-5,
                   solver_type='quick'):
    if not 0 < real_time_factor <= 4:
        raise ValueError('Use a bounded simulation rate in (0,4]')
    tree = ET.parse(original)
    physics = tree.getroot().find('world/physics')
    if solver_type not in ('quick', 'world'):
        raise ValueError('Unsupported ODE solver')
    set_text(physics, 'ode/solver/type', solver_type)
    set_text(physics, 'real_time_update_rate', 1000*real_time_factor)
    set_text(physics, 'real_time_factor', real_time_factor)
    set_text(physics, 'ode/constraints/cfm', constraint_cfm)
    set_text(physics, 'ode/constraints/contact_surface_layer', contact_surface_layer)
    ET.SubElement(tree.getroot().find('world'), 'plugin',
                  name='phase2_properties', filename='libgazebo_ros_properties.so')
    ET.indent(tree, space='  ')
    tree.write(destination, encoding='unicode', xml_declaration=False)


class Actuator:
    """Causal command latency and exact first-order ZOH response; no extra slew limit."""
    def __init__(self, parameters):
        from collections import deque
        self.p = parameters
        self.queue = deque()
        self.target = (0.0, 0.0)
        self.output = (0.0, 0.0)

    def push(self, time, v, omega):
        if not all(math.isfinite(a) for a in (time, v, omega)):
            raise ValueError('Non-finite actuator command')
        values=[]
        for value,key in [(v,'command_resolution_v'),(omega,'command_resolution_w')]:
            resolution=self.p.get(key,0.)
            if not math.isfinite(resolution) or resolution<0:
                raise ValueError('Command resolution must be finite and nonnegative')
            # Native turtlebot3_node casts int32(msg.* * 100), truncating
            # towards zero before OpenCR applies its motor dynamics.
            values.append(math.trunc(value*(1/resolution))*resolution if resolution else value)
        v,omega=values
        self.queue.append((time+self.p['command_latency'], v, omega))

    def update(self, now, dt):
        while self.queue and self.queue[0][0] <= now:
            _, v, omega = self.queue.popleft()
            self.target = v, omega
        if dt <= 0 or not math.isfinite(dt):
            raise ValueError('Invalid actuator dt')
        self.output = tuple(target+(old-target)*math.exp(-dt/tau) if tau > 0 else target
                            for old, target, tau in zip(self.output, self.target,
                                                       (self.p['motor_tau_v'], self.p['motor_tau_w'])))
        # Body command -> nominal calibrated wheel angular targets -> physical
        # plugin body coordinates. Actual plugin and geometry remain consistent.
        v, w = self.output
        left = (v-0.5*SEPARATION*w)/RADIUS
        right = (v+0.5*SEPARATION*w)/RADIUS
        bound = 0.22/RADIUS
        left, right = max(-bound, min(bound, left)), max(-bound, min(bound, right))
        physical_radius = RADIUS*self.p['radius_scale']
        separation = SEPARATION*self.p['separation_scale']
        return physical_radius*(left+right)/2, physical_radius*(right-left)/separation


class ImuMeasurements:
    """AHRS orientation error; raw gyro bias is separate and never integrated twice."""
    def __init__(self, parameters, seed):
        self.p = parameters
        self.rng = random.Random(seed+100000)
        self.first = self.last = None
        self.noise = 0.0
        for name in ('imu_yaw_noise', 'imu_noise_tau', 'imu_latency', 'imu_dropout_duration'):
            if not math.isfinite(parameters.get(name, 0)) or parameters.get(name, 0) < 0:
                raise ValueError(f'Invalid {name}')
        if not 0 <= parameters.get('imu_drop_probability', 0) <= 1:
            raise ValueError('Invalid IMU loss probability')
        for name in ('imu_yaw_bias', 'imu_yaw_drift_rate', 'imu_gyro_bias'):
            if not math.isfinite(parameters.get(name, 0)):
                raise ValueError(f'Invalid {name}')

    def measure(self, stamp, sensor_yaw, sensor_gyro):
        if self.last is not None and stamp <= self.last:
            raise ValueError('IMU timestamps must increase')
        sigma, tau = self.p.get('imu_yaw_noise', .003), self.p.get('imu_noise_tau', 0)
        if self.first is None:
            self.first = stamp
            self.noise = self.rng.gauss(0, sigma)
        elif tau > 0:
            alpha = math.exp(-(stamp-self.last)/tau)
            self.noise = alpha*self.noise+sigma*math.sqrt(1-alpha*alpha)*self.rng.gauss(0, 1)
        else:
            self.noise = self.rng.gauss(0, sigma)
        self.last = stamp
        elapsed = stamp-self.first
        measured = (sensor_yaw+self.p.get('imu_yaw_bias', 0)+
                    self.p.get('imu_yaw_drift_rate', 0)*elapsed+self.noise)
        probability = self.p.get('imu_drop_probability', 0)
        dropped = bool(probability and self.rng.random() < probability)
        start = self.p.get('imu_dropout_start', 1e100)
        dropped |= start <= elapsed < start+self.p.get('imu_dropout_duration', 0)
        return measured, sensor_gyro+self.p.get('imu_gyro_bias', 0), dropped


class Encoder:
    """Only wheel joint positions enter this estimator. Ground truth is unavailable."""
    def __init__(self, parameters, seed):
        self.p = parameters
        self.rng = random.Random(seed)
        self.last = None
        self.pose = (0.0, 0.0, 0.0)
        self.origin_time = None
        self.mode = parameters.get('odometry_mode', 'wheel_only')
        if self.mode not in ('wheel_only', 'wheel_imu'):
            raise ValueError('Unknown odometry mode')
        self.last_imu_yaw = None

    def update(self, stamp, left, right, imu_yaw=None):
        if self.mode == 'wheel_imu' and (imu_yaw is None or not math.isfinite(imu_yaw)):
            raise ValueError('wheel_imu requires timestamp-aligned finite IMU yaw')
        tick = 2*math.pi/self.p['encoder_ticks']
        measured = tuple(round(v/tick)*tick for v in (left, right))
        if self.last is None:
            self.last = (stamp, *measured)
            self.origin_time = stamp
            self.last_imu_yaw = imu_yaw
            return self.pose, (0.0, 0.0)
        old_time, old_left, old_right = self.last
        if stamp <= old_time:
            raise ValueError('Encoder stamps must increase')
        dl, dr = measured[0]-old_left, measured[1]-old_right
        std = self.p['encoder_increment_noise']
        dl = RADIUS*(dl*self.p['encoder_left_scale']+self.rng.gauss(0, std))
        dr = RADIUS*(dr*self.p['encoder_right_scale']+self.rng.gauss(0, std))
        distance, angle = (dl+dr)/2, (dr-dl)/SEPARATION
        if self.mode == 'wheel_imu':
            delta = imu_yaw-self.last_imu_yaw
            angle = math.atan2(math.sin(delta), math.cos(delta))
            self.last_imu_yaw = imu_yaw
        x, y, theta = self.pose
        # Exact constant-curvature integration for each encoder increment.
        scale = math.sin(angle/2)/(angle/2) if abs(angle) > 1e-10 else 1.0
        if self.mode == 'wheel_imu':
            scale = 1.0  # Match native Burger's midpoint translation update.
        self.pose = (x+distance*scale*math.cos(theta+angle/2),
                     y+distance*scale*math.sin(theta+angle/2), theta+angle)
        self.last = (stamp, *measured)
        return self.pose, (distance/(stamp-old_time), angle/(stamp-old_time))


def rotate_vector(vector, quaternion):
    """Rotate a 3D vector by a unit quaternion (x,y,z,w)."""
    qx, qy, qz, qw = quaternion
    x, y, z = vector
    uv = (qy*z-qz*y, qz*x-qx*z, qx*y-qy*x)
    uuv = (qy*uv[2]-qz*uv[1], qz*uv[0]-qx*uv[2], qx*uv[1]-qy*uv[0])
    return tuple(vector[i]+2*(qw*uv[i]+uuv[i]) for i in range(3))


def blower_wrench(blower, position, quaternion, elapsed):
    """World output wrench from a world/body push and a COM-relative lever arm."""
    if (not blower['enabled'] or elapsed<blower['start'] or
            (not blower.get('continuous_until_finish',False) and elapsed>=blower['start']+blower['duration'])):
        return (0.0,)*6
    if blower.get('load_model') == 'mesh_jet':
        from .mesh_jet import jet_wrench
        return jet_wrench(blower, quaternion)
    distance = math.dist(position, blower['position'])
    if blower['activation_mode'] == 'spatial_region' and distance > blower['influence_radius']:
        return (0.0,)*6
    direction = blower['direction']; norm = math.sqrt(sum(v*v for v in direction))
    if norm < 1e-12:
        raise ValueError('Blower direction cannot be zero')
    attenuation = min(1.0, (blower['reference_distance']/max(distance, 0.1))**blower['distance_exponent'])
    force = tuple(blower['force']*attenuation*v/norm for v in direction)
    frame = blower.get('direction_frame', 'world')
    if frame not in ('world', 'body'):
        raise ValueError('Direction frame must be world or body')
    if frame == 'body':
        force = rotate_vector(force, quaternion)
    rotated = rotate_vector(blower['offset_from_com'], quaternion)
    torque = (rotated[1]*force[2]-rotated[2]*force[1],
              rotated[2]*force[0]-rotated[0]*force[2],
              rotated[0]*force[1]-rotated[1]*force[0])
    external_torque = blower.get('torque', (0., 0., 0.))
    if len(external_torque) != 3 or not all(math.isfinite(v) for v in external_torque):
        raise ValueError('External torque requires three finite world-frame components')
    if elapsed < blower['start']+blower.get('boost_duration', 0.):
        boost = blower.get('boost_torque', (0., 0., 0.))
        if len(boost) != 3 or not all(math.isfinite(v) for v in boost):
            raise ValueError('Boost torque requires three finite world-frame components')
        external_torque = tuple(external_torque[i]+boost[i] for i in range(3))
    torque = tuple(torque[i]+attenuation*external_torque[i] for i in range(3))
    return force+torque
