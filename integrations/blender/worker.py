"""Trusted bpy operations. Input is validated by the studio, never executed as code."""
import json
import math
import random
import sys
import time
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def material(name, color, metallic=.2, roughness=.4):
    item = bpy.data.materials.new(name)
    item.diffuse_color = color
    item.use_nodes = True
    shader = item.node_tree.nodes.get("Principled BSDF")
    shader.inputs['Base Color'].default_value = color
    shader.inputs['Metallic'].default_value = metallic
    shader.inputs['Roughness'].default_value = roughness
    return item


def primitive(name, shape, size, position, rotation=(0, 0, 0), bevel=0):
    if shape == 'cylinder':
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=size[0], depth=size[2]*2)
    elif shape == 'sphere':
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=size[0])
    else:
        bpy.ops.mesh.primitive_cube_add(size=2)
        bpy.context.object.scale = size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    item = bpy.context.object
    item.name = name
    item.location = position
    item.rotation_euler = rotation
    if bevel:
        mod = item.modifiers.new('Manufactured edges', 'BEVEL')
        mod.width = min(bevel, min(size)/3)
        mod.segments = 1
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return item


def build(folder, program):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = 'METRIC'
    bpy.context.scene.unit_settings.scale_length = 1
    meshes = []
    for assembly in program['assemblies']:
        mat = material(assembly['name'], assembly['color'], assembly['metallic'], assembly['roughness'])
        objects, collisions = [], []
        for index, part in enumerate(assembly['parts']):
            item = primitive(f"{assembly['name']}_{index}", part['shape'], part['size'], part['position'], part['euler_xyz'], part['bevel'])
            item.data.materials.append(mat)
            bpy.context.view_layer.update()
            if part['collision']:
                # Each separate part keeps gaps and openings. This is an AABB,
                # not a convex hull of the entire machine or bin.
                corners = [item.matrix_world @ Vector(c) for c in item.bound_box]
                low = [min(c[i] for c in corners) for i in range(3)]
                high = [max(c[i] for c in corners) for i in range(3)]
                collisions.append({'position': [(a+b)/2 for a,b in zip(low, high)],
                    'size': [(b-a)/2 for a,b in zip(low, high)]})
            objects.append(item)
        vertices, faces = [], []
        for item in objects:
            offset = len(vertices)
            item.data.calc_loop_triangles()
            vertices.extend([list(item.matrix_world @ v.co) for v in item.data.vertices])
            faces.extend([[offset+i for i in t.vertices] for t in item.data.loop_triangles])
        if len(vertices) > 1200 or len(faces) > 2400:
            raise ValueError('Generated mesh exceeds geometry budget')
        low = [min(v[i] for v in vertices) for i in range(3)]
        high = [max(v[i] for v in vertices) for i in range(3)]
        obj = '\n'.join(['v '+' '.join(f'{x:.8f}' for x in v) for v in vertices]+['f '+' '.join(str(i+1) for i in f) for f in faces])+'\n'
        (folder/(assembly['name']+'.obj')).write_text(obj)
        meshes.append({'name': assembly['name'], 'color': assembly['color'], 'position': [(a+b)/2 for a,b in zip(low,high)],
            'size': [(b-a)/2 for a,b in zip(low,high)], 'collisions': collisions,
            'vertices': len(vertices), 'triangles': len(faces)})
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/'scene.blend'))
    (folder/'manifest.json').write_text(json.dumps({'format':'studio-blender-v1','blender_version':bpy.app.version_string,
        'units':'metres','up_axis':'Z','collision_method':'separate part AABBs','meshes':meshes},indent=2))


def preview(folder, geoms):
    blend_path = folder / 'scene.blend'
    if blend_path.is_file():
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.unit_settings.system = 'METRIC'
        bpy.context.scene.unit_settings.scale_length = 1
    non_floor_points = []
    for geom in geoms:
        if geom['color'][3] == 0:
            continue
        kind = geom['type']
        if kind == 'mesh':
            data = bpy.data.meshes.new(geom['name'])
            data.from_pydata(geom['vertices'], [], geom['faces'])
            for polygon in data.polygons:
                polygon.use_smooth = True
            data.update()
            item = bpy.data.objects.new(geom['name'], data)
            bpy.context.collection.objects.link(item)
        elif kind in ('capsule', 'plane', 'ellipsoid'):
            vertices, faces = primitive_mesh(kind, geom['size'])
            data = bpy.data.meshes.new(geom['name'])
            data.from_pydata(vertices, [], faces)
            data.update()
            _smooth(data, kind)
            item = bpy.data.objects.new(geom['name'], data)
            bpy.context.collection.objects.link(item)
        else:
            size = geom['size']
            if kind == 'cylinder':
                size = [size[0], size[0], size[1]]
            item = primitive(geom['name'], kind, size, [0, 0, 0])
        transform = Matrix([geom['matrix'][i:i+3] for i in range(0, 9, 3)]).to_4x4()
        transform.translation = Vector(geom['position'])
        item.matrix_world = transform
        roughness = 0.78 if kind == 'plane' else 0.42
        metallic = 0.0 if kind == 'plane' else 0.18
        item.data.materials.append(material(geom['name'], geom['color'], metallic=metallic, roughness=roughness))
        if kind != 'plane':
            bpy.context.view_layer.update()
            for corner in item.bound_box:
                non_floor_points.append(item.matrix_world @ Vector(corner))
    scene = bpy.context.scene
    if (folder/'ROBOT_ASSETS_LICENSE.txt').is_file():
        bpy.data.texts.new('ROBOT_ASSETS_LICENSE.txt').write((folder/'ROBOT_ASSETS_LICENSE.txt').read_text())
    # Auto-frame camera and lights for both tabletop scenes and full rooms/humanoids.
    if non_floor_points:
        low = Vector((min(p.x for p in non_floor_points), min(p.y for p in non_floor_points), min(p.z for p in non_floor_points)))
        high = Vector((max(p.x for p in non_floor_points), max(p.y for p in non_floor_points), max(p.z for p in non_floor_points)))
        extent = high - low
        span = max(extent.x, extent.y, extent.z)
        if span > 1.45 or high.z > 0.85:
            target = (low + high) * 0.5
            target.z = max(target.z, low.z + extent.z * 0.42)
            dist = max(2.2, extent.length * 0.98)
            cam_loc = target + Vector((-dist * 0.48, -dist * 0.88, max(0.95, dist * 0.44)))
            light_scale = max(1.0, dist / 2.2)
        else:
            target = Vector((0, 0, .14))
            cam_loc = Vector((1.35, -1.65, 1.25))
            light_scale = 1.0
    else:
        target = Vector((0, 0, .14))
        cam_loc = Vector((1.35, -1.65, 1.25))
        light_scale = 1.0
    bpy.ops.object.camera_add(location=tuple(cam_loc))
    camera = bpy.context.object
    camera.rotation_euler = (target - camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.lens = 40 if light_scale > 1.0 else 45
    camera.data.clip_end = 100.0
    scene.camera = camera
    for position, power, size in [
        ((target.x, target.y - 0.5 * light_scale, target.z + 2.5 * light_scale), 180 * (light_scale ** 2), 3 * light_scale),
        ((target.x - 0.9 * light_scale, target.y + 0.6 * light_scale, target.z + 1.8 * light_scale), 120 * (light_scale ** 2), 2 * light_scale),
    ]:
        bpy.ops.object.light_add(type='AREA', location=position)
        lamp = bpy.context.object
        lamp.data.energy = power
        lamp.data.shape = 'DISK'
        lamp.data.size = size
    scene.world = bpy.data.worlds.new('Studio world')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.18, .21, .24, 1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = .55
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 12
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 6
    scene.render.resolution_x = 768
    scene.render.resolution_y = 576
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = str(folder/'preview.png')
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/'scene.blend'))
    bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------------------
# Trajectory re-rendering. The studio samples MuJoCo states and camera poses;
# this worker only rebuilds declared geometry and renders it. No field of the
# payload is evaluated, imported, or used as a path outside ``folder``.
# ---------------------------------------------------------------------------
TRAJECTORY_FORMAT = 'studio-blender-trajectory-v1'
TRAJECTORY_CAMERAS = ('overview', 'wrist')
TRAJECTORY_ENGINES = ('CYCLES', 'BLENDER_EEVEE_NEXT')
TRAJECTORY_PRESETS = ('studio', 'warm_factory', 'cool_lab', 'randomized')
TRAJECTORY_GEOM_TYPES = ('box', 'sphere', 'cylinder', 'capsule', 'ellipsoid', 'plane', 'mesh')
TRAJECTORY_LIMITS = {'frames': 32, 'width': 640, 'height': 480, 'min_width': 16, 'min_height': 16,
    'min_samples': 4, 'max_samples': 32, 'geoms': 512, 'vertices': 650000, 'faces': 1200000, 'name': 63}

# Base looks. Every value is jittered from the seed; 'randomized' samples the
# full ranges instead so repeated seeds give a domain-randomized dataset.
TRAJECTORY_LOOKS = {
    'studio': {'key_energy': 220., 'key_position': (.0, -.6, 2.4), 'key_kelvin': 5600., 'fill_energy': 110.,
        'fill_position': (-1.0, .7, 1.7), 'fill_kelvin': 6200., 'table_roughness': .45, 'table_tint': (1., 1., 1.),
        'world_color': (.18, .21, .24), 'world_strength': .5, 'floor_color': (.30, .31, .33)},
    'warm_factory': {'key_energy': 260., 'key_position': (.5, -.8, 2.2), 'key_kelvin': 3400., 'fill_energy': 90.,
        'fill_position': (-1.1, .9, 1.5), 'fill_kelvin': 4200., 'table_roughness': .7, 'table_tint': (1.06, .97, .86),
        'world_color': (.24, .18, .12), 'world_strength': .45, 'floor_color': (.27, .23, .19)},
    'cool_lab': {'key_energy': 200., 'key_position': (-.3, -.5, 2.6), 'key_kelvin': 7500., 'fill_energy': 130.,
        'fill_position': (1.0, .8, 1.8), 'fill_kelvin': 7000., 'table_roughness': .25, 'table_tint': (.92, .98, 1.06),
        'world_color': (.13, .18, .25), 'world_strength': .6, 'floor_color': (.33, .36, .40)},
}


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return float(value)


def _vector(values, length, label):
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f'{label} must contain {length} numbers')
    return [_finite(v, label) for v in values]


def _round(values, digits=4):
    return [round(v, digits) for v in values]


def kelvin_to_rgb(kelvin):
    """Approximate black-body colour (Tanner Helland fit), returned in linear RGB."""
    temp = min(max(float(kelvin), 1000.), 40000.)/100.
    if temp <= 66:
        red = 255.
        green = 99.4708025861*math.log(temp)-161.1195681661
        blue = 0. if temp <= 19 else 138.5177312231*math.log(temp-10)-305.0447927307
    else:
        red = 329.698727446*((temp-60)**-.1332047592)
        green = 288.1221695283*((temp-60)**-.0755148492)
        blue = 255.
    def linear(channel):
        c = min(max(channel, 0.), 255.)/255.
        return c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4
    return [round(linear(c), 5) for c in (red, green, blue)]


def resolve_randomization(preset, seed):
    """Deterministic lighting/material/world parameters for a preset and seed."""
    if preset not in TRAJECTORY_PRESETS:
        raise ValueError('Unsupported domain randomization preset')
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31-1:
        raise ValueError('Seed must be an integer between 0 and 2147483647')
    rng = random.Random(f'{TRAJECTORY_FORMAT}:{preset}:{seed}')
    clamp = lambda v, low, high: min(max(v, low), high)
    if preset == 'randomized':
        azimuth, elevation = rng.uniform(0, 2*math.pi), rng.uniform(.75, 1.35)
        radius = rng.uniform(2.0, 2.8)
        look = {'key_energy': rng.uniform(120, 360),
            'key_position': (radius*math.cos(azimuth)*math.cos(elevation), radius*math.sin(azimuth)*math.cos(elevation), radius*math.sin(elevation)),
            'key_kelvin': rng.uniform(2800, 8000), 'fill_energy': rng.uniform(40, 200),
            'fill_position': (-radius*math.cos(azimuth)*.8, -radius*math.sin(azimuth)*.8, rng.uniform(1.2, 2.0)),
            'fill_kelvin': rng.uniform(3200, 8000), 'table_roughness': rng.uniform(.15, .85),
            'table_tint': tuple(rng.uniform(.85, 1.15) for _ in range(3)),
            'world_color': tuple(rng.uniform(.05, .35) for _ in range(3)), 'world_strength': rng.uniform(.25, .9),
            'floor_color': tuple(rng.uniform(.15, .5) for _ in range(3))}
    else:
        base = TRAJECTORY_LOOKS[preset]
        look = {'key_energy': base['key_energy']*rng.uniform(.9, 1.1),
            'key_position': tuple(v+rng.uniform(-.15, .15) for v in base['key_position']),
            'key_kelvin': base['key_kelvin']+rng.uniform(-300, 300), 'fill_energy': base['fill_energy']*rng.uniform(.9, 1.1),
            'fill_position': tuple(v+rng.uniform(-.15, .15) for v in base['fill_position']),
            'fill_kelvin': base['fill_kelvin']+rng.uniform(-300, 300),
            'table_roughness': clamp(base['table_roughness']+rng.uniform(-.05, .05), .05, .95),
            'table_tint': tuple(clamp(v+rng.uniform(-.03, .03), .7, 1.3) for v in base['table_tint']),
            'world_color': tuple(clamp(v+rng.uniform(-.02, .02), 0., 1.) for v in base['world_color']),
            'world_strength': base['world_strength']*rng.uniform(.92, 1.08),
            'floor_color': tuple(clamp(v+rng.uniform(-.02, .02), 0., 1.) for v in base['floor_color'])}
    return {'preset': preset, 'seed': seed,
        'key_light': {'energy': round(look['key_energy'], 3), 'position': _round(look['key_position']),
            'kelvin': round(look['key_kelvin'], 1), 'color': kelvin_to_rgb(look['key_kelvin'])},
        'fill_light': {'energy': round(look['fill_energy'], 3), 'position': _round(look['fill_position']),
            'kelvin': round(look['fill_kelvin'], 1), 'color': kelvin_to_rgb(look['fill_kelvin'])},
        'table': {'roughness': round(look['table_roughness'], 4), 'tint': _round(look['table_tint'])},
        'world': {'color': _round(look['world_color']), 'strength': round(look['world_strength'], 4)},
        'floor': {'color': _round(look['floor_color'])}}


def validate_trajectory(payload):
    """Re-check every bound the studio enforced; the worker trusts no caller."""
    if not isinstance(payload, dict) or payload.get('format') != TRAJECTORY_FORMAT:
        raise ValueError('Unsupported trajectory format')
    limits = TRAJECTORY_LIMITS
    cameras = payload.get('cameras')
    if not isinstance(cameras, list) or not cameras or len(set(cameras)) != len(cameras) or any(c not in TRAJECTORY_CAMERAS for c in cameras):
        raise ValueError('Cameras must be a non-empty subset of overview and wrist')
    resolution = payload.get('resolution', {'width': 320, 'height': 240})
    if not isinstance(resolution, dict):
        raise ValueError('Resolution must contain width and height')
    width, height = resolution.get('width', 320), resolution.get('height', 240)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (width, height)) or not (
            limits['min_width'] <= width <= limits['width'] and limits['min_height'] <= height <= limits['height']):
        raise ValueError('Resolution must be at most 640x480')
    samples = payload.get('samples', 8)
    if isinstance(samples, bool) or not isinstance(samples, int) or not limits['min_samples'] <= samples <= limits['max_samples']:
        raise ValueError('Samples must be between 4 and 32')
    engine = payload.get('engine', 'CYCLES')
    if engine not in TRAJECTORY_ENGINES:
        raise ValueError('Engine must be CYCLES or BLENDER_EEVEE_NEXT')
    randomization = payload.get('domain_randomization', {'preset': 'studio', 'seed': 0})
    if not isinstance(randomization, dict):
        raise ValueError('Domain randomization must name a preset and seed')
    look = resolve_randomization(randomization.get('preset', 'studio'), randomization.get('seed', 0))
    frames = payload.get('frames')
    if not isinstance(frames, list) or not 1 <= len(frames) <= limits['frames']:
        raise ValueError('A trajectory render needs between 1 and 32 frames')
    definitions = payload.get('geoms')
    if not definitions and isinstance(frames[0], dict):
        definitions = frames[0].get('geoms')
    if not isinstance(definitions, list) or not 1 <= len(definitions) <= limits['geoms']:
        raise ValueError('A trajectory render needs between 1 and 512 geoms')
    geoms, names, vertex_total, face_total = [], set(), 0, 0
    for geom in definitions:
        if not isinstance(geom, dict):
            raise ValueError('Each geom must be an object')
        name = geom.get('name')
        if not isinstance(name, str) or not 1 <= len(name) <= limits['name'] or name in names or any(ord(c) < 32 for c in name):
            raise ValueError('Geom names must be unique printable strings of at most 63 characters')
        names.add(name)
        kind = geom.get('type')
        if kind not in TRAJECTORY_GEOM_TYPES:
            raise ValueError(f'Unsupported geom type for {name}')
        color = _vector(geom.get('color', [.7, .7, .7, 1]), 4, f'{name} color')
        if any(not 0 <= c <= 1 for c in color):
            raise ValueError(f'{name} color must be between 0 and 1')
        item = {'name': name, 'type': kind, 'color': color, 'role': geom.get('role') if geom.get('role') in ('table', 'floor') else None,
            'size': [abs(v) for v in _vector(geom.get('size', [0, 0, 0]), 3, f'{name} size')]}
        if kind == 'mesh':
            vertices, faces = geom.get('mesh_vertices'), geom.get('mesh_faces')
            if not isinstance(vertices, list) or not isinstance(faces, list) or not vertices or not faces:
                raise ValueError(f'{name} mesh needs vertices and faces')
            vertex_total += len(vertices); face_total += len(faces)
            if vertex_total > limits['vertices'] or face_total > limits['faces']:
                raise ValueError('Trajectory meshes exceed the geometry budget')
            item['mesh_vertices'] = [_vector(v, 3, f'{name} vertex') for v in vertices]
            count = len(vertices)
            item['mesh_faces'] = []
            for face in faces:
                if not isinstance(face, list) or len(face) != 3 or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < count for i in face):
                    raise ValueError(f'{name} mesh face indexes are invalid')
                item['mesh_faces'].append(list(face))
        geoms.append(item)
    poses = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError('Each frame must be an object')
        placements = {}
        for geom in frame.get('geoms') or []:
            if not isinstance(geom, dict) or geom.get('name') not in names:
                raise ValueError(f'Frame {index} moves an undeclared geom')
            placements[geom['name']] = (_vector(geom.get('position'), 3, 'geom position'), _vector(geom.get('matrix'), 9, 'geom matrix'))
        if index == 0:
            for geom in definitions:
                if geom['name'] not in placements:
                    placements[geom['name']] = (_vector(geom.get('position'), 3, 'geom position'), _vector(geom.get('matrix'), 9, 'geom matrix'))
        camera_poses = frame.get('camera_poses')
        if not isinstance(camera_poses, dict) or any(c not in camera_poses for c in cameras):
            raise ValueError(f'Frame {index} is missing a requested camera pose')
        views = {}
        for camera in cameras:
            pose = camera_poses[camera]
            if not isinstance(pose, dict):
                raise ValueError('Camera poses must be objects')
            fovy = _finite(pose.get('fovy', 45), 'camera fovy')
            if not 1 <= fovy <= 170:
                raise ValueError('Camera fovy must be between 1 and 170 degrees')
            views[camera] = {'position': _vector(pose.get('position'), 3, 'camera position'),
                'matrix': _vector(pose.get('matrix'), 9, 'camera matrix'), 'fovy': fovy}
        source_index = frame.get('source_index', index)
        if isinstance(source_index, bool) or not isinstance(source_index, int) or source_index < 0:
            raise ValueError('Frame source index must be a non-negative integer')
        poses.append({'t': _finite(frame.get('t', 0), 'frame time'), 'source_index': source_index,
            'placements': placements, 'cameras': views})
    floor_z = _finite(payload.get('floor_z', -.75), 'floor height')
    return {'cameras': cameras, 'width': width, 'height': height, 'samples': samples, 'engine': engine,
        'look': look, 'geoms': geoms, 'frames': poses, 'floor_z': min(max(floor_z, -5.), 5.)}


def _rigid(position, matrix):
    """MuJoCo row-major xmat + xpos as a Blender world matrix (same axes)."""
    m = matrix
    return Matrix(((m[0], m[1], m[2], position[0]), (m[3], m[4], m[5], position[1]),
        (m[6], m[7], m[8], position[2]), (0., 0., 0., 1.)))


def _ring(radius_x, radius_y, z, segments):
    return [(radius_x*math.cos(2*math.pi*i/segments), radius_y*math.sin(2*math.pi*i/segments), z) for i in range(segments)]


def primitive_mesh(kind, size, segments=24, rings=12):
    """Vertices/faces in the geom frame with MuJoCo size semantics (half extents)."""
    sx, sy, sz = (max(v, 1e-4) for v in size)
    if kind == 'box':
        vertices = [(x*sx, y*sy, z*sz) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return vertices, faces
    if kind == 'plane':
        hx, hy = (size[0] or 5.), (size[1] or 5.)
        return [(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)], [(0, 1, 2, 3)]
    if kind == 'cylinder':
        vertices = _ring(sx, sx, -sy, segments)+_ring(sx, sx, sy, segments)
        faces = [(i, (i+1) % segments, segments+(i+1) % segments, segments+i) for i in range(segments)]
        faces += [tuple(reversed(range(segments))), tuple(range(segments, 2*segments))]
        return vertices, faces
    # Sphere, ellipsoid, and capsule share a UV layout; the capsule splits the
    # rings into two hemispheres displaced by its half length.
    radii = {'sphere': (sx, sx, sx), 'ellipsoid': (sx, sy, sz), 'capsule': (sx, sx, sx)}[kind]
    offset = sy if kind == 'capsule' else 0.
    if kind == 'capsule':
        half = rings//2
        bands = [(l, -offset) for l in range(1, half+1)]+[(l, offset) for l in range(half, rings)]
    else:
        bands = [(l, 0.) for l in range(1, rings)]
    vertices, levels = [(0., 0., -radii[2]-offset)], []
    for level, shift in bands:
        angle = -math.pi/2+math.pi*level/rings
        levels.append(len(vertices))
        vertices += _ring(radii[0]*math.cos(angle), radii[1]*math.cos(angle), radii[2]*math.sin(angle)+shift, segments)
    top = len(vertices)
    vertices.append((0., 0., radii[2]+offset))
    faces = [(0, levels[0]+(i+1) % segments, levels[0]+i) for i in range(segments)]
    for low, high in zip(levels, levels[1:]):
        faces += [(low+i, low+(i+1) % segments, high+(i+1) % segments, high+i) for i in range(segments)]
    faces += [(levels[-1]+i, levels[-1]+(i+1) % segments, top) for i in range(segments)]
    return vertices, faces


def _smooth(data, kind):
    if kind in ('box', 'plane'):
        return
    for polygon in data.polygons:
        polygon.use_smooth = True
    if kind in ('cylinder', 'mesh') and hasattr(data, 'set_sharp_from_angle'):
        data.set_sharp_from_angle(angle=math.radians(35))


def _trajectory_object(geom, look, materials):
    if geom['type'] == 'mesh':
        vertices, faces = geom['mesh_vertices'], geom['mesh_faces']
    else:
        vertices, faces = primitive_mesh(geom['type'], geom['size'])
    data = bpy.data.meshes.new(geom['name'])
    data.from_pydata(vertices, [], faces)
    data.update()
    _smooth(data, geom['type'])
    item = bpy.data.objects.new(geom['name'], data)
    bpy.context.collection.objects.link(item)
    color = list(geom['color'])
    roughness, metallic = .45, .15
    if geom['role'] == 'table':
        color = [min(max(c*t, 0.), 1.) for c, t in zip(color[:3], look['table']['tint'])]+[1.]
        roughness, metallic = look['table']['roughness'], 0.
    key = (tuple(round(c, 4) for c in color), roughness, metallic)
    if key not in materials:
        materials[key] = material(f'trajectory_material_{len(materials)}', color, metallic, roughness)
    item.data.materials.append(materials[key])
    return item


def _trajectory_light(name, light):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy = light['energy']
    data.color = light['color']
    data.shape = 'DISK'
    data.size = 2.5
    item = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(item)
    item.location = light['position']
    item.rotation_euler = (Vector((0, 0, .1))-Vector(light['position'])).to_track_quat('-Z', 'Y').to_euler()
    return item


def _set_engine(scene, requested, samples):
    if requested == 'CYCLES':
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = samples
        try:
            scene.cycles.use_denoising = True
        except (AttributeError, TypeError):
            pass
        return 'CYCLES'
    # EEVEE Next was renamed back to BLENDER_EEVEE in Blender 5; accept either build.
    for identifier in ('BLENDER_EEVEE_NEXT', 'BLENDER_EEVEE'):
        try:
            scene.render.engine = identifier
        except TypeError:
            continue
        scene.eevee.taa_render_samples = samples
        return identifier
    raise ValueError('This Blender build has no EEVEE renderer')


def render_trajectory(folder, payload):
    started = time.perf_counter()
    config = validate_trajectory(payload)
    look = config['look']
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1
    materials, objects = {}, {}
    for geom in config['geoms']:
        objects[geom['name']] = _trajectory_object(geom, look, materials)
    floor_data = bpy.data.meshes.new('studio_floor')
    floor_vertices, floor_faces = primitive_mesh('plane', [6., 6., 0.])
    floor_data.from_pydata(floor_vertices, [], floor_faces)
    floor_data.update()
    floor = bpy.data.objects.new('studio_floor', floor_data)
    bpy.context.collection.objects.link(floor)
    floor.location = (0., 0., config['floor_z'])
    floor.data.materials.append(material('studio_floor', look['floor']['color']+[1.], 0., .8))
    _trajectory_light('key_light', look['key_light'])
    _trajectory_light('fill_light', look['fill_light'])
    scene.world = bpy.data.worlds.new('Trajectory world')
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes['Background']
    background.inputs[0].default_value = look['world']['color']+[1.]
    background.inputs[1].default_value = look['world']['strength']
    cameras = {}
    for name in config['cameras']:
        data = bpy.data.cameras.new(name)
        data.sensor_fit = 'VERTICAL'
        data.clip_start = .005
        data.clip_end = 50.
        item = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(item)
        cameras[name] = item
    engine = _set_engine(scene, config['engine'], config['samples'])
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 6
    scene.render.resolution_x = config['width']
    scene.render.resolution_y = config['height']
    scene.render.resolution_percentage = 100
    scene.render.use_file_extension = False
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.quality = 90
    for name in config['cameras']:
        (folder/'frames'/name).mkdir(parents=True, exist_ok=True)
    setup_seconds = time.perf_counter()-started
    records = []
    for index, frame in enumerate(config['frames']):
        # The scene is built once; each sample only moves rigid transforms.
        for name, (position, matrix) in frame['placements'].items():
            objects[name].matrix_world = _rigid(position, matrix)
        images, seconds = {}, {}
        for name in config['cameras']:
            pose = frame['cameras'][name]
            camera = cameras[name]
            camera.matrix_world = _rigid(pose['position'], pose['matrix'])
            camera.data.angle_y = math.radians(pose['fovy'])
            scene.camera = camera
            bpy.context.view_layer.update()
            relative = f'frames/{name}/frame_{index:04d}.jpg'
            scene.render.filepath = str(folder/relative)
            tick = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            seconds[name] = round(time.perf_counter()-tick, 4)
            if not (folder/relative).is_file():
                raise ValueError('Blender did not write a trajectory frame')
            images[name] = relative
        records.append({'index': index, 'source_index': frame['source_index'], 't': frame['t'],
            'images': images, 'render_seconds': seconds})
    total = time.perf_counter()-started
    (folder/'manifest.json').write_text(json.dumps({'format': TRAJECTORY_FORMAT,
        'blender_version': str(bpy.app.version_string), 'engine': engine, 'requested_engine': config['engine'],
        'samples': config['samples'], 'resolution': {'width': config['width'], 'height': config['height']},
        'cameras': config['cameras'], 'domain_randomization': look, 'frame_count': len(records),
        'objects': len(objects), 'materials': len(materials), 'frames': records,
        'timing': {'scene_setup_seconds': round(setup_seconds, 4), 'render_seconds': round(total-setup_seconds, 4),
            'total_seconds': round(total, 4)}}, indent=2))

if __name__ == '__main__':
    mode, directory = sys.argv[1:3]
    folder=Path(directory).resolve()
    if mode=='build':
        build(folder,json.loads((folder/'design.json').read_text()))
    elif mode=='preview':
        preview(folder,json.loads((folder/'fixture.json').read_text()))
    elif mode=='render_trajectory':
        render_trajectory(folder,json.loads((folder/'trajectory.json').read_text()))
    else:
        raise ValueError('Unsupported Blender worker operation')
