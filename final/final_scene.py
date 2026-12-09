import json
import numpy as np
import math
import os
import trimesh

class PainterlyParticles:
    def __init__(self, 
                 positions,
                 normals,
                 tangents,
                 sizes,
                 color_deltas,
                 angle_deltas,
                 stroke_aspect_deltas):
        self.positions = positions
        self.normals = normals
        self.tangents = tangents
        self.sizes = sizes
        self.color_deltas = color_deltas
        self.angle_deltas = angle_deltas
        self.stroke_aspect_deltas = stroke_aspect_deltas

class TriangleMesh:
    """
        A TriangleMesh contains the following:
        vertices -> [N, 3] float numpy array
        faces -> [M, 3] int numpy array
        vertex_colors -> [N, 3] float numpy array
        vertex_normals -> [N, 3] float numpy array
        vertex_uvs -> [N, 2] float numpy array
        model_matrix -> [4, 4] numpy array
        material -> {'Kd': (float, float, float),
                      'texture': string,
                      'Ks': (float, float, float)
                      'exponent': float}
    """
    def __init__(self,
                 vertices,
                 faces,
                 vertex_colors,
                 vertex_normals,
                 vertex_uvs,
                 model_matrix,
                 transform_keyframes,
                 material,
                 particles):
        self.vertices = vertices
        self.faces = faces
        self.vertex_colors = vertex_colors
        self.vertex_normals = vertex_normals
        self.vertex_uvs = vertex_uvs
        self.model_matrix = model_matrix
        self.transform_keyframes = transform_keyframes
        self.material = material
        self.particles = particles

    def __repr__(self):
        return (
            f"TriangleMesh(\n"
            f"  vertices={self.vertices},\n"
            f"  faces={self.faces},\n"
            f"  vertex_colors={self.vertex_colors},\n"
            f"  vertex_normals={self.vertex_normals},\n"
            f"  vertex_uvs={self.vertex_uvs},\n"
            f"  model_matrix={self.model_matrix}\n"
            f"  transform_keyframes={self.transform_keyframes}\n"
            f"  material={self.material}\n"
            f"  particles={self.particles}\n"
            f")"
        )

class Camera:
    """
        A Camera contains the following:
        cam_to_world -> [4, 4] numpy array
        transform_keyframes -> [Transform]
        Transform ->  {'time': float,
                       'transform': [{'scale'|'translate'|'rotate_x'|'rotate_y'|'rotate_z'|'lookat': transformation values}]}
        resolution -> (int, int)
        s -> float
        z_near -> float
    """
    def __init__(self,
                 cam_to_world,
                 transform_keyframes,
                 resolution,
                 s,
                 z_near):
        self.cam_to_world = cam_to_world
        self.transform_keyframes = transform_keyframes
        self.resolution = resolution
        self.s = s
        self.z_near = z_near

    def __repr__(self):
        return (
            f"Camera(\n"
            f"  cam_to_world={self.cam_to_world},\n"
            f"  transform_keyframes={self.transform_keyframes},\n"
            f"  resolution={self.resolution},\n"
            f"  s={self.s},\n"
            f"  z_near={self.z_near}\n"
            f")"
        )

class Scene:
    """
        A Scene contains the following:
        camera -> Camera
        background -> (float, float, float)
        meshes -> [TriangleMesh]
        duration -> float (for HW 2.4)
        light_dir -> (float, float, float) (for HW2.7)
        light_color -> (float, float, float) (for HW2.7)
    """
    def __init__(self,
                 camera,
                 background,
                 meshes,
                 duration,
                 light_dir,
                 light_color,
                 painterly=None):
        self.camera = camera
        self.background = background
        self.meshes = meshes
        self.duration = duration
        self.light_dir = light_dir
        self.light_color = light_color
        self.painterly = painterly

    def __repr__(self):
        return (
            f"Scene(\n"
            f"  camera={self.camera},\n"
            f"  background={self.background},\n"
            f"  meshes={self.meshes},\n"
            f"  duration={self.duration}\n"
            f"  light_dir={self.light_dir}\n"
            f"  light_color={self.light_color}\n"
            f")"
        )

def parse_triangle_mesh(filename: str) -> TriangleMesh:
    if filename.lower().endswith('.ply'):
        mesh = trimesh.load_mesh(filename, process=False)

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)

        # The "mesh.vertex_normals" call 
        # computes normals if they aren't stored in the PLY
        vertex_normals = np.asarray(
            mesh.vertex_normals, dtype=np.float32)

        uv = getattr(mesh.visual, 'uv', None)
        if uv is not None:
            vertex_uvs = np.asarray(uv, dtype=np.float32)
        else:
            # if there's no UVs we set everything to 00
            vertex_uvs = np.zeros(
                (len(vertices), 2), dtype=np.float32)

        if mesh.visual.kind == 'vertex':
            vertex_colors = np.asarray(
                mesh.visual.vertex_colors[:, :3],
                dtype=np.float32) / 255.0
        else:
            vertex_colors = np.ones_like(vertices)

    else:
        with open(filename, 'r') as f:
            mesh = json.load(f)

        vertices = np.array(mesh['vertices'], dtype=np.float32)
        faces = np.array(mesh['faces'], dtype=np.int32)
        vertex_colors = np.array(
            mesh['vertex_colors'], dtype=np.float32)

        if 'vertex_normals' in mesh:
            vertex_normals = np.array(
                mesh['vertex_normals'], dtype=np.float32)
        else:
            # Generate smooth vertex normals.
            tri_mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                process=False)
            vertex_normals = np.asarray(
                tri_mesh.vertex_normals, dtype=np.float32)

        vertex_uvs = np.array(
            mesh.get('vertex_uvs',
                     np.zeros((len(vertices), 2))),
            dtype=np.float32)

    return TriangleMesh(
        vertices, faces, vertex_colors,
        vertex_normals, vertex_uvs,
        model_matrix=np.eye(4, dtype=np.float32),
        transform_keyframes=[],
        material={},
        particles=None)

def compose_transformations(transformations):
    """
        Given a list of transformations, compose them into a matrix.
    """
    F = np.eye(4, dtype=np.float32)
    for transform in transformations:
        if "lookat" in transform:
            p = np.array(transform["lookat"]["position"])
            t = np.array(transform["lookat"]["target"])
            u = np.array(transform["lookat"]["up"])

            d = t - p
            r = np.cross(d, u)

            d = d / np.linalg.norm(d)
            r = r / np.linalg.norm(r)

            U = np.cross(r, d)

            F = np.array([
                [r[0], U[0], -d[0], p[0]], 
                [r[1], U[1], -d[1], p[1]], 
                [r[2], U[2], -d[2], p[2]],
                [   0,    0,     0,    1] 
            ]) @ F # i think this multiplication isn't necessary

        elif "translate" in transform:
            x = transform["translate"][0]
            y = transform["translate"][1]
            z = transform["translate"][2]
            F = np.array([
                [1, 0, 0, x], 
                [0, 1, 0, y], 
                [0, 0, 1, z],
                [0, 0, 0, 1] 
            ]) @ F
        elif "scale" in transform:
            x = transform["scale"][0]
            y = transform["scale"][1]
            z = transform["scale"][2]
            F = np.array([
                [x, 0, 0, 0], 
                [0, y, 0, 0], 
                [0, 0, z, 0],
                [0, 0, 0, 1] 
            ]) @ F
        elif "rotate_x" in transform:
            theta = np.radians(transform["rotate_x"][0])
            st = np.sin(theta)
            ct = np.cos(theta)
            F = np.array([
                [1,  0,   0, 0], 
                [0, ct, -st, 0], 
                [0, st,  ct, 0],
                [0,  0,   0, 1] 
            ]) @ F
        elif "rotate_y" in transform:
            theta = np.radians(transform["rotate_y"][0])
            st = np.sin(theta)
            ct = np.cos(theta)
            F = np.array([
                [ ct,  0,  st, 0], 
                [  0,  1,   0, 0], 
                [-st,  0,  ct, 0],
                [  0,  0,   0, 1]
            ]) @ F
        elif "rotate_z" in transform:
            theta = np.radians(transform["rotate_z"][0])
            st = np.sin(theta)
            ct = np.cos(theta)
            F = np.array([
                [ct, -st, 0, 0], 
                [st,  ct, 0, 0], 
                [ 0,   0, 1, 0],
                [ 0,   0, 0, 1]
            ]) @ F
    return F

def parse_scene(filename : str) -> Scene:
    scene_dir = os.path.dirname(filename)
    with open(filename, 'r') as f:
        scene = json.load(f)
        duration = 1.0
        if 'duration' in scene:
            duration = scene['duration']
        camera = scene['camera']
        cam_to_world = np.eye(4, dtype=np.float32)
        if 'transform' in camera:
            cam_to_world = compose_transformations(camera['transform'])
        transform_keyframes = []
        if 'transform_keyframes' in camera:
            transform_keyframes = camera['transform_keyframes']
        camera = Camera(cam_to_world,
                        transform_keyframes,
                        camera.get('resolution', (640, 480)),
                        camera.get('s', 1.0),
                        camera.get('z_near', 1e-3))
        background = scene['background']
        painterly = scene.get('painterly', {})
        if 'density' in painterly:
            density = painterly['density']
        else:
            pixel_size = 2 * camera.s / camera.resolution[1]
            density = painterly.get('stroke_density', 0.245) / (painterly.get('brush_size', 20.0) * pixel_size) ** 2
        print(density)
        meshes = []
        for index, obj in enumerate(scene['objects']):
            mesh_filename = os.path.join(scene_dir, obj['filename'])
            mesh = parse_triangle_mesh(mesh_filename)

            if 'transform' in obj:
                mesh.model_matrix = compose_transformations(obj['transform'])
            if 'transform_keyframes' in obj:
                mesh.transform_keyframes = obj['transform_keyframes']
            world_matrix = mesh.model_matrix
            if mesh.transform_keyframes:
                world_matrix = compose_transformations(mesh.transform_keyframes[0]['transform'])
            particle_count = max(1, round(density * world_area(mesh, world_matrix)))
            scatter_particles(mesh, particle_count, index)
            # Use dictionary merging to set default material parameters
            mesh.material = {
                'Kd': [0.5, 0.5, 0.5],
                'Ks': [0.5, 0.5, 0.5],
                'exponent': 32.0,
                **obj.get('material', {})
            }
            meshes.append(mesh)

        light_dir = (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        light_color = (1.0, 1.0, 1.0)
        if 'light' in scene:
            light = scene['light']
            if 'light_dir' in light:
                light_dir = light['light_dir']
                # normalize to unit direction
                light_dir = tuple((np.asarray(light_dir) / np.linalg.norm(light_dir)).tolist())
            if 'light_color' in light:
                light_color = light['light_color']

    painterly_settings = {
        'brush_size': painterly.get('brush_size', 20.0),
        'density': density,
        'stroke_aspect': painterly.get('stroke_aspect', 0.5),
    }

    return Scene(camera, background, meshes, duration, light_dir, light_color,
                 painterly_settings)

def world_area(mesh, world_matrix):
    vertices = mesh.vertices.astype(np.float64) @ world_matrix[:3, :3].T
    triangles = vertices[mesh.faces]
    return 0.5 * np.linalg.norm(np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0]), 
        axis=1).sum()

def scatter_particles(mesh, particle_count, seed):
    # scatter painterly particles over the mesh

    tri_mesh = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        process=False
    )
    positions, face_indices = trimesh.sample.sample_surface_even(
        tri_mesh,
        count=particle_count,
        seed=seed
    )
    
    # sample_surface_even is not guaranteed to return exact given number
    particle_count = len(positions)
    barycentric = trimesh.triangles.points_to_barycentric(
        tri_mesh.triangles[face_indices], positions)
    face_vertices = mesh.faces[face_indices]
    n0 = mesh.vertex_normals[face_vertices[:, 0]]
    n1 = mesh.vertex_normals[face_vertices[:, 1]]
    n2 = mesh.vertex_normals[face_vertices[:, 2]]
    w0 = barycentric[:, 0:1]
    w1 = barycentric[:, 1:2]
    w2 = barycentric[:, 2:3]
    normals = w0 * n0 + w1 * n1 + w2 * n2
    normals = (normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype(np.float32)
    positions = np.asarray(positions, dtype=np.float32)

    # meier obtains orientation from a reference picture
    # (like by sampling geometry)
    # I will store orientation by particle and calculate 
    # it using the UV map that is already used by texturing
    verts = mesh.vertices[mesh.faces].astype(np.float64)
    uvs = mesh.vertex_uvs[mesh.faces].astype(np.float64)

    edge1 = verts[:, 1] - verts[:, 0]
    edge2 = verts[:, 2] - verts[:, 0]
    du1, dv1 = uvs[:, 1, 0] - uvs[:, 0, 0], uvs[:, 1, 1] - uvs[:, 0, 1]
    du2, dv2 = uvs[:, 2, 0] - uvs[:, 0, 0], uvs[:, 2, 1] - uvs[:, 0, 1]

    det = du1 * dv2 - du2 * dv1
    valid_uv = np.abs(det) > 1e-12

    dPdu = np.zeros_like(edge1)
    dPdu[valid_uv] = (
        edge1[valid_uv] * dv2[valid_uv, None] - edge2[valid_uv] * dv1[valid_uv, None]
    ) / det[valid_uv, None]

    tangents = dPdu[face_indices]
    tangents -= np.sum(tangents * normals, axis=1, keepdims=True) * normals

    # degenerate uvs
    missing = np.linalg.norm(tangents, axis=1) <= 1e-6
    if np.any(missing):
        n = normals[missing]
        # .9 is arbitrary
        ref = np.where(np.abs(n[:, 0:1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        tangents[missing] = np.cross(ref, n)

    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents.astype(np.float32)
    
    rng = np.random.default_rng(seed=seed)
    sizes = rng.uniform(
        low=0.5,
        high=1.5,
        size=particle_count
    ).astype(np.float32)
    color_deltas = rng.uniform(
        low=-0.05,
        high=0.05,
        size=(particle_count, 3)
    ).astype(np.float32)
    angle_deltas = np.radians(rng.uniform(
        low=-10,
        high=10,
        size=particle_count
    )).astype(np.float32)
    stroke_aspect_deltas = rng.uniform(
        low=-0.25,
        high=0.25,
        size=particle_count
    ).astype(np.float32)

    mesh.particles = PainterlyParticles(positions, normals, tangents, sizes, color_deltas, angle_deltas, stroke_aspect_deltas)