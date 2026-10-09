#!/usr/bin/env python3
"""Deterministic 3D triangle rasterizer for a virtual inspection task (synthetic data generator).

Public version of the renderer used in the authors' synthetic experiments (IGA26-PEF-DP-009).
Kept unchanged: camera model, meshes, z-buffer rasterizer, layout sampler (object_poses), render()
and the metres prompt (prompt()). Removed: the pipeline that composited the objects onto private
room photographs (background preparation, dataset generation and its storage paths). Use
render(None, objects) for a flat background, or pass {'path': <your image>} as background.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LANCZOS = getattr(Image, 'Resampling', Image).LANCZOS

SEED = 20261004
IDS = ['red_sphere', 'blue_cube', 'green_cylinder']
COLORS = [(226, 34, 34), (32, 75, 227), (27, 177, 66)]
W, H, F = 640, 480, 790.0
PLANE_Z = 0.10
HOVER = 0.10


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def rng_for(tag):
    return np.random.default_rng(int(hashlib.sha256(f'{SEED}:{tag}'.encode()).hexdigest()[:16], 16))


def camera():
    origin = np.array([0.35, -0.47, 0.57])
    aim = np.array([0.35, 0.00, 0.12])
    forward = (aim - origin) / np.linalg.norm(aim - origin)
    right = np.cross(forward, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    extrinsic = np.eye(4); extrinsic[:3, :3] = rotation; extrinsic[:3, 3] = -rotation @ origin
    return {'frame': 'virtual_base', 'width': W, 'height': H,
            'intrinsics': [[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]],
            'T_virtual_base_to_optical': extrinsic.tolist(),
            'T_virtual_base_from_camera': np.linalg.inv(extrinsic).tolist(),
            'optical_convention': 'x right; y down; z forward; pixel centers at (u+0.5,v+0.5)',
            'source': 'exact synthetic specification; independent of physical room camera/ToF'}


CAMERA = camera()


def project(vertices):
    matrix = np.asarray(CAMERA['T_virtual_base_to_optical'])
    c = np.asarray(vertices) @ matrix[:3, :3].T + matrix[:3, 3]
    uv = c[:, :2] * F / c[:, 2, None] + [W / 2, H / 2]
    return uv, c[:, 2]


def mesh(kind, height, center, yaw=0.0):
    vertices, faces = [], []
    radius = height / 2
    if kind == 'blue_cube' or kind == 'gray_prism':
        scale = np.array([height, height, height]) / 2
        if kind == 'gray_prism':
            scale[0] *= 0.65; scale[1] *= 0.75
        vertices = [[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]]
        vertices = np.asarray(vertices) * scale
        faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
                 (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
                 (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    elif kind == 'green_cylinder':
        n = 24
        for z in [-radius, radius]:
            vertices.extend([[radius * math.cos(i * 2 * math.pi / n), radius * math.sin(i * 2 * math.pi / n), z] for i in range(n)])
        vertices.extend([[0, 0, -radius], [0, 0, radius]])
        for i in range(n):
            j = (i + 1) % n
            faces.extend([(i, j, n + j), (i, n + j, n + i), (2*n, j, i), (2*n+1, n+i, n+j)])
    elif kind == 'red_sphere':
        n, levels = 24, 12
        vertices = [[0, 0, -radius]]
        for k in range(1, levels):
            phi = -math.pi/2 + k*math.pi/levels
            vertices.extend([[radius*math.cos(phi)*math.cos(i*2*math.pi/n), radius*math.cos(phi)*math.sin(i*2*math.pi/n), radius*math.sin(phi)] for i in range(n)])
        vertices.append([0, 0, radius]); top = len(vertices)-1
        for i in range(n):
            j=(i+1)%n; faces.extend([(0,1+j,1+i),(top,1+(levels-2)*n+i,1+(levels-2)*n+j)])
        for k in range(levels-2):
            for i in range(n):
                j=(i+1)%n; a=1+k*n+i; b=1+k*n+j; c=1+(k+1)*n+j; d=1+(k+1)*n+i
                faces.extend([(a,b,c),(a,c,d)])
    else:
        raise ValueError(kind)
    vertices = np.asarray(vertices, dtype=float)
    rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    return vertices @ rotation.T + np.asarray(center), faces


def draw_mesh(rgb, depth, object_map, vertices, faces, color, object_index):
    uv, z = project(vertices)
    light = np.array([-0.35, -0.35, 1.0]); light /= np.linalg.norm(light)
    for face in faces:
        ix = np.array(face); p=uv[ix]; dz=z[ix]
        if min(dz) <= 0:
            raise ValueError('Mesh crosses virtual camera near plane')
        left, top = np.floor(p.min(axis=0)).astype(int); right, bottom = np.ceil(p.max(axis=0)).astype(int)
        left=max(0,left);top=max(0,top);right=min(W-1,right);bottom=min(H-1,bottom)
        if right < left or bottom < top:
            continue
        xs,ys=np.meshgrid(np.arange(left,right+1)+.5,np.arange(top,bottom+1)+.5)
        denom=(p[1,1]-p[2,1])*(p[0,0]-p[2,0])+(p[2,0]-p[1,0])*(p[0,1]-p[2,1])
        if abs(denom)<1e-8:
            continue
        a=((p[1,1]-p[2,1])*(xs-p[2,0])+(p[2,0]-p[1,0])*(ys-p[2,1]))/denom
        b=((p[2,1]-p[0,1])*(xs-p[2,0])+(p[0,0]-p[2,0])*(ys-p[2,1]))/denom
        c=1-a-b; inside=(a>=-1e-7)&(b>=-1e-7)&(c>=-1e-7)
        reciprocal=a/dz[0]+b/dz[1]+c/dz[2]
        distances=np.divide(1.,reciprocal,out=np.full_like(reciprocal,np.inf),where=reciprocal>0)
        region=depth[top:bottom+1,left:right+1]; visible=inside&(distances<region)
        normal=np.cross(vertices[ix[1]]-vertices[ix[0]], vertices[ix[2]]-vertices[ix[0]])
        normal/=max(np.linalg.norm(normal),1e-10)
        shade=.50+.50*abs(float(normal@light))
        rgb[top:bottom+1,left:right+1][visible]=np.clip(np.asarray(color)*shade,0,255).astype(np.uint8)
        region[visible]=distances[visible]
        object_map[top:bottom+1,left:right+1][visible]=object_index


def object_poses(layout_id):
    rng=rng_for(layout_id)
    for attempt in range(2000):
        positions=rng.uniform([.26,-.11],[.44,.11],size=(3,2))
        if min(np.linalg.norm(positions[i]-positions[j]) for i in range(3) for j in range(i)) < .075:
            continue
        heights=rng.uniform(.03,.05,3)
        yaw=rng.uniform(-math.pi,math.pi,3)
        objects=[]
        for i, name in enumerate(IDS):
            center=[round(float(positions[i,0]),6),round(float(positions[i,1]),6),round(float(PLANE_Z+heights[i]/2),6)]
            height=round(float(heights[i]),6)
            center[2]=round(PLANE_Z+height/2,7)
            target=[center[0],center[1],round(PLANE_Z+height+HOVER,6)]
            v,f=mesh(name,height,center,float(yaw[i]))
            uv,z=project(v)
            if uv.min()<20 or np.any(uv.max(axis=0)>[W-20,H-20]):
                break
            objects.append({'object_id':name,'height_m':height,'center_xyz_m':center,'yaw_rad':round(float(yaw[i]),8),
                            'target_xyz_m':target,'mesh_vertices':len(v),'mesh_triangles':len(f),
                            'top_z_from_mesh':round(float(v[:,2].max()),6),'projected_bbox_xyxy':[round(float(x),3) for x in [*uv.min(axis=0),*uv.max(axis=0)]]})
        if len(objects)==3:
            # Reject projected bounding-box intersections, so target meshes
            # cannot occlude each other in the primary images.
            separated=True
            for i in range(3):
                for j in range(i):
                    a=objects[i]['projected_bbox_xyxy'];b=objects[j]['projected_bbox_xyxy']
                    if not (a[2]+3<b[0] or b[2]+3<a[0] or a[3]+3<b[1] or b[3]+3<a[1]):
                        separated=False
            if not separated:
                continue
            return objects
    raise RuntimeError('Cannot generate valid nonoverlapping layout')


def render(background, objects, distractor=False):
    if background is None:
        rgb=np.full((H,W,3),[164,171,181],np.uint8)
    else:
        with Image.open(background['path']) as im:
            rgb=np.asarray(ImageOps.fit(im.convert('RGB'),(W,H),method=LANCZOS)).copy()
    depth=np.full((H,W),np.inf); object_map=np.full((H,W),-1,np.int16)
    table=np.array([[.225,-.15,PLANE_Z],[.475,-.15,PLANE_Z],[.475,.15,PLANE_Z],[.225,.15,PLANE_Z]])
    draw_mesh(rgb,depth,object_map,table,[(0,1,2),(0,2,3)],(204,204,195),-1)
    for i,obj in enumerate(objects):
        v,f=mesh(obj['object_id'],obj['height_m'],obj['center_xyz_m'],obj['yaw_rad'])
        draw_mesh(rgb,depth,object_map,v,f,COLORS[i],i)
    counts={IDS[i]:int((object_map==i).sum()) for i in range(3)}
    before=counts.copy()
    if distractor:
        v,f=mesh('gray_prism',.055,[.465,.12,.1275],.20)
        draw_mesh(rgb,depth,object_map,v,f,(125,125,125),3)
        counts={IDS[i]:int((object_map==i).sum()) for i in range(3)}
        if any(counts[name]<.8*before[name] for name in IDS):
            raise ValueError('Stress distractor occludes >20% target area')
    if min(counts.values())<200:
        raise ValueError(f'Insufficient object visibility: {counts}')
    return Image.fromarray(rgb), counts


def prompt(name):
    return ('This is a synthetic calibrated virtual-base inspection scene. The three foreground objects sit on a virtual plane at z=0.10 m. '
            'Ignore physical room background geometry. Return the INSPECT hover point 0.10 m above the upper center of the '+name+'. '
            'Coordinates are SI meters in virtual_base. Reply with only strict JSON {"object_id":"'+name+'","target_xyz_m":[x,y,z]}. '
            'Classes are red_sphere, blue_cube, green_cylinder. Image 640x480, pinhole fx=fy=790, cx=320, cy=240 in pixels. '
            'OpenCV optical convention x right, y down, z forward; pixel centers at (u+0.5,v+0.5). '
            'T_virtual_base_from_camera='+json.dumps(CAMERA['T_virtual_base_from_camera'],separators=(',',':'))+'. '
            'Workspace x 0.25 to 0.45 m, y -0.12 to 0.12 m. Target z equals object top z plus 0.10 m.')
