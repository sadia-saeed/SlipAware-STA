"""Uncalibrated, momentum-conserving jet / CAD interception approximation.

The stock visual STL geometry determines first-hit area and pressure centroid.
This is a quasi-steady drag sensitivity model, not CFD or a target-force
measurement. No truth pose or jet information enters the tracking controller.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np


def transform(pose):
    values = [float(v) for v in (pose.text if pose is not None else '0 0 0 0 0 0').split()]
    if len(values) != 6 or not all(math.isfinite(v) for v in values):
        raise ValueError('SDF pose must contain six finite values')
    if pose is not None and pose.get('relative_to', '') not in ('', '__model__'):
        raise ValueError('Jet CAD audit requires resolved model-relative SDF poses')
    x,y,z,r,p,h = values
    cr,sr,cp,sp,ch,sh = math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(h),math.sin(h)
    matrix = np.eye(4)
    matrix[:3,:3] = [[ch*cp,ch*sp*sr-sh*cr,ch*sp*cr+sh*sr],
        [sh*cp,sh*sp*sr+ch*cr,sh*sp*cr-ch*sr],[-sp,cp*sr,cp*cr]]
    matrix[:3,3] = x,y,z
    return matrix


def audit_model(path):
    """Aggregate actual generated masses/inertias using the parallel-axis rule."""
    links=[]
    for link in ET.parse(path).findall('model/link'):
        inertial = link.find('inertial')
        if inertial is None:
            raise ValueError(f'Missing explicit inertial for {link.get("name")}')
        mass=float(inertial.findtext('mass'))
        frame=transform(link.find('pose'))@transform(inertial.find('pose'))
        ixx,iyy,izz,ixy,ixz,iyz=[float(inertial.findtext('inertia/'+key,'0')) for key in
                                ('ixx','iyy','izz','ixy','ixz','iyz')]
        inertia=np.array([[ixx,ixy,ixz],[ixy,iyy,iyz],[ixz,iyz,izz]])
        inertia=frame[:3,:3]@inertia@frame[:3,:3].T
        if not math.isfinite(mass) or mass<=0 or not np.all(np.linalg.eigvalsh(inertia)>0):
            raise ValueError('Invalid generated mass/inertia')
        links.append(dict(name=link.get('name'),mass_kg=mass,com_model_m=frame[:3,3].tolist(),inertia_kg_m2=inertia.tolist()))
    total=sum(link['mass_kg'] for link in links)
    center=sum(link['mass_kg']*np.array(link['com_model_m']) for link in links)/total
    aggregate=np.zeros((3,3))
    for link in links:
        r=np.array(link['com_model_m'])-center
        aggregate+=np.array(link['inertia_kg_m2'])+link['mass_kg']*(np.dot(r,r)*np.eye(3)-np.outer(r,r))
    return dict(mass_kg=total,com_model_m=center.tolist(),inertia_at_com_kg_m2=aggregate.tolist(),links=links,
        stock_published_mass_kg=1.,mass_matches_stock_within_2_percent=abs(total-1.)<.02,
        source='https://emanual.robotis.com/docs/en/platform/turtlebot3/features/',
        hardware_mass_or_com_measured=False,
        interpretation='Audit of generated SDF, not measurement of the physical robot or payload')


def read_cad(model, assets):
    triangles=[]; sources=[]
    for link in ET.parse(model).findall('model/link'):
        for visual in link.findall('visual'):
            mesh=visual.find('geometry/mesh')
            if mesh is None:
                continue
            uri=mesh.findtext('uri')
            if not uri.startswith('model://'):
                raise ValueError('Unsupported mesh URI for jet audit: '+uri)
            path=Path(assets)/'models'/uri[len('model://'):]
            raw=path.read_bytes()
            count=struct.unpack_from('<I',raw,80)[0]
            if len(raw)!=84+50*count:
                raise ValueError('Jet CAD sampler requires a binary STL: '+str(path))
            dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
            vertices=np.frombuffer(raw,dtype=dtype,offset=84,count=count)['vertices'].astype(float)
            scale=np.array([float(v) for v in mesh.findtext('scale','1 1 1').split()])
            frame=transform(link.find('pose'))@transform(visual.find('pose'))
            vertices=(vertices*scale)@frame[:3,:3].T+frame[:3,3]
            triangles.append(vertices)
            sources.append(dict(link=link.get('name'),uri=uri,sha256=hashlib.sha256(raw).hexdigest(),triangles=count,
                                scale=scale.tolist(),transform_model=frame.tolist()))
    if not triangles:
        raise ValueError('No visual CAD mesh found')
    return np.concatenate(triangles),sources


def validate_jet(jet, source_force):
    for key in ('nozzle_diameter_m','standoff_m','air_density_kg_m3','drag_coefficient'):
        if not math.isfinite(jet[key]) or jet[key]<=0:
            raise ValueError('Jet '+key+' must be positive and finite')
    for key in ('aim_height_model_m','aim_lateral_offset_m'):
        if key=='aim_height_model_m' and jet[key] is None:continue
        if not math.isfinite(jet[key]):raise ValueError('Jet aim must be finite')
    if not 0 <= jet['spread_half_angle_deg'] <= 25 or jet['drag_coefficient']>2:
        raise ValueError('Jet spread must be 0–25 deg and Cd no more than 2 in this momentum-budget model')
    if not isinstance(jet['ray_grid'],int) or not 24<=jet['ray_grid']<=256:
        raise ValueError('Jet ray grid must be an integer in 24..256')
    if not isinstance(jet['angular_samples'],int) or not 16<=jet['angular_samples']<=360:
        raise ValueError('Jet angular samples must be an integer in 16..360')
    velocity=math.sqrt(source_force/(jet['air_density_kg_m3']*math.pi*(jet['nozzle_diameter_m']/2)**2))
    if velocity>52.1:
        raise ValueError('Assumed uniform nozzle profile exceeds Makita maximum air speed; check nozzle diameter/profile')
    if velocity*math.pi*(jet['nozzle_diameter_m']/2)**2*60>13.0:
        raise ValueError('Assumed uniform nozzle profile exceeds Makita maximum airflow; check nozzle diameter/profile')
    return velocity


def prepare_jet(metadata, directory, assets, cache):
    """Compile/sample CAD once per geometry/jet setting; cache only derived data."""
    jet=metadata['physical']['blower']['jet']
    source=metadata['physical']['blower']['force']
    audit=audit_model(Path(directory)/'model.sdf')
    if jet['aim_height_model_m'] is None:
        jet['aim_height_model_m']=audit['com_model_m'][2]
        jet['aim_height_reference']='Audited assembly COM height; controlled reference aim, not measured operator aim'
    velocity=validate_jet(jet,source)
    vertices,sources=read_cad(Path(directory)/'model.sdf',assets)
    base=next(link for link in audit['links'] if link['name']=='base_link')['com_model_m']
    code=Path(__file__).with_name('jet_mesh_sampler.cpp')
    signature=hashlib.sha256(json.dumps(dict(jet=jet,source=source,base=base,meshes=sources,
        sampler=hashlib.sha256(code.read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    table=cache/(signature+'.csv')
    if not table.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            temp=Path(temporary);binary=cache/('sampler_'+hashlib.sha256(code.read_bytes()).hexdigest()[:16])
            if not binary.exists():
                subprocess.run(['g++','-std=c++17','-O3','-DNDEBUG',str(code),'-o',str(temp/'sampler')],check=True,capture_output=True)
                os.replace(temp/'sampler',binary)
            with (temp/'triangles.bin').open('wb') as stream:
                stream.write(struct.pack('<Q',len(vertices)))
                stream.write(vertices.astype('<f8').tobytes())
            subprocess.run([str(binary),str(temp/'triangles.bin'),str(temp/'table.csv'),str(source),
                str(jet['nozzle_diameter_m']/2),str(math.radians(jet['spread_half_angle_deg'])),
                str(jet['standoff_m']),str(jet['drag_coefficient']),str(jet['aim_height_model_m']),
                str(jet['aim_lateral_offset_m']),str(jet['ray_grid']),str(jet['angular_samples']),str(base[0])],
                check=True,capture_output=True)
            os.replace(temp/'table.csv',table)
    with table.open() as stream:
        rows=[[float(v) for v in row] for row in list(csv.reader(stream))[1:]]
    if (len(rows)!=jet['angular_samples'] or any(len(row)!=6 for row in rows)
            or not np.all(np.isfinite(rows))
            or any(row[1]<0 or row[1]>.5*jet['drag_coefficient']*source+1e-8 for row in rows)):
        raise ValueError('Invalid CAD jet cache: '+str(table))
    jet.update(table=rows,base_link_com_model_m=base,cache_sha256=signature)
    forces=[row[1] for row in rows]
    description=dict(method='First-hit CAD ray interception + uniform spreading jet + 0.5 Cd rho U^2 drag',
        force_range_over_body_azimuth_n=[min(forces),max(forces)],source_momentum_n=source,
        source_uniform_velocity_mps=velocity,source_uniform_air_volume_m3_per_min=velocity*math.pi*(jet['nozzle_diameter_m']/2)**2*60,
        parameters={k:v for k,v in jet.items() if k!='table'},cad_sources=sources,
        cad_bounds_model_m=[vertices.reshape(-1,3).min(axis=0).tolist(),vertices.reshape(-1,3).max(axis=0).tolist()],
        hardware_equivalence_validated=False,
        assumptions=['Nozzle diameter, spread, Cd, aim and target force are unmeasured.',
            'Nozzle follows the moving target to maintain nominal standoff; direction is selected separately.',
            'Rigid CAD assembly, first exposed surface only; no lift, jet deflection or CFD.',
            'Upright azimuth lookup; large-tilt trials terminate at the existing guard.',
            'The source momentum uses the blowing-force rating as an assumed model input, not a target measurement.'],
        drag_reference='https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/')
    audit['cad_bounds_model_m']=description['cad_bounds_model_m']
    for name,value in [('model_audit.json',audit),('jet_model.json',description)]:
        (Path(directory)/name).write_text(json.dumps(value,indent=2)+'\n')
    metadata['blower_model']['jet_model']=description
    return metadata


def jet_force_and_centroid(blower, quaternion):
    from .simulation_model import rotate_vector
    direction=np.array(blower['direction'],dtype=float);direction/=np.linalg.norm(direction)
    jet=blower['jet'];rows=jet['table'];qx,qy,qz,qw=quaternion
    heading=math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
    azimuth=math.atan2(direction[1],direction[0])
    if blower.get('direction_frame','world')=='world':azimuth-=heading
    else:direction=np.array(rotate_vector(direction,quaternion))
    phase=(azimuth%(2*math.pi))*len(rows)/(2*math.pi)
    i=int(phase);fraction=phase-i;a,b=rows[i],rows[(i+1)%len(rows)]
    force=(1-fraction)*a[1]+fraction*b[1]
    if force<1e-12:return np.zeros(3),np.array(jet['base_link_com_model_m'])
    cp=((1-fraction)*a[1]*np.array(a[2:5])+fraction*b[1]*np.array(b[2:5]))/force
    return force*direction,cp


def jet_wrench(blower, quaternion):
    from .simulation_model import rotate_vector
    linear,cp=jet_force_and_centroid(blower,quaternion)
    jet=blower['jet']
    arm=rotate_vector(cp-np.array(jet['base_link_com_model_m']),quaternion)
    torque=np.cross(arm,linear)
    return tuple(float(v) for v in np.r_[linear,torque])
