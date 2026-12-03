import slangpy as spy
import buffer
import window
import numpy as np
import image
from PIL import Image
import os
from . import final_scene

def interpolate_transformation(transform_keyframes, t):
    # Find the two keyframes surrounding t and linearly
    # interpolate the corresponding transformation parameters.
    #
    # Return a list of transformations in the same format
    # as the "transform" field in the scene JSON.
    interp_transforms = []
    for i, frame1 in enumerate(transform_keyframes):
        if i == 0:
            continue
        frame0 = transform_keyframes[i - 1]
        t0 = frame0["time"] 
        t1 = frame1["time"]
        if t <= t1 and t >= t0:
            w = (t - t0) / (t1 - t0)
            for j, operation in enumerate(frame1["transform"]):
                name = list(operation)[0]
                if name == "lookat":
                    new_vals = {}
                    for key in operation[name]:
                        vals = np.array(operation[name][key])
                        vals0 = np.array(frame0["transform"][j][name][key])
                        new_vals[key] = (1-w) * vals0 + w * vals
                else:
                    vals = np.array(operation[name])
                    vals0 = np.array(frame0["transform"][j][name])
                    new_vals = (1-w) * vals0 + w * vals
                interp_transforms.append({f"{name}": new_vals});
            return interp_transforms
    return interp_transforms

def create_brush_texture(slang_device, brush_dir):
    filename = os.path.join(brush_dir, "dry_brush_1.png")
    gray = np.asarray(
        Image.open(filename).convert('L').resize((32, 32), Image.LANCZOS),
        dtype=np.uint8)
    rgba = np.full((*gray.shape, 4), 255, dtype=np.uint8)
    rgba[..., 3] = gray
    height, width = rgba.shape[:2]

    return slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba8_unorm_srgb,
        usage=spy.TextureUsage.shader_resource,
        data=np.array(rgba, dtype=np.uint8, copy=True, order='C').ravel()
    )

def create_Kd_texture(slang_device, material, scene_dir):
    if 'texture' in material:
        filename = os.path.join(scene_dir, material['texture'])
        rgba = np.asarray(
            Image.open(filename).convert('RGBA'),
            dtype=np.uint8)
    else:
        color = material['Kd']
        rgba = np.array(
            [[[*color, 1.0]]], dtype=np.float32)
        rgba = np.uint8(np.round(np.clip(rgba, 0, 1) * 255))

    height, width = rgba.shape[:2]

    return slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba8_unorm_srgb,
        usage=spy.TextureUsage.shader_resource,
        data=np.array(rgba, dtype=np.uint8, copy=True, order='C').ravel()
    )

def final(args):
    slang_device = spy.create_device()
    program = slang_device.load_program(
        "final/hw_reference.slang",
        ["vertex_main", "fragment_main"]
    )

    painterly_program = slang_device.load_program(
        "final/painterly.slang",
        ["vertex_main", "fragment_main"]
    )

    scene = final_scene.parse_scene(args.scene)
    camera = scene.camera
    width = camera.resolution[0]
    height = camera.resolution[1]
    a = width / height
    brush_size = 20.0

    # Upload meshes to GPU
    gpu_meshes = []
    for mesh in scene.meshes:
        vertices = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertices, 'float3')
        vertex_normals = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_normals, 'float3')
        vertex_uvs = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_uvs, 'float2')
        indices_host = np.ascontiguousarray(
            mesh.faces.reshape(-1), dtype=np.uint32)
        indices = slang_device.create_buffer(
            size=indices_host.nbytes,
            usage=spy.BufferUsage.index_buffer,
            data=indices_host
        )

        render_state = spy.RenderState({
            'viewports': [spy.Viewport.from_size(width, height)],
            'scissor_rects': [spy.ScissorRect.from_size(width, height)],
            'index_buffer': spy.BufferOffsetPair(indices),
            'index_format': spy.IndexFormat.uint32,
        })

        gpu_meshes.append({
            'vertices': vertices,
            'indices': indices,
            'vertex_normals': vertex_normals,
            'vertex_uvs': vertex_uvs,
            'render_state': render_state
        })

    gpu_particles = []
    for mesh in scene.meshes:
        positions = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.particles.positions, 'float3')
        normals = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.particles.normals, 'float3')
        color_deltas = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.particles.color_deltas, 'float3')
        sizes = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.particles.sizes, 'float')

        render_state = spy.RenderState({
            'viewports': [spy.Viewport.from_size(width, height)],
            'scissor_rects': [spy.ScissorRect.from_size(width, height)],
        })

        gpu_particles.append({
            'positions': positions,
            'normals': normals,
            'count': len(mesh.particles.positions),
            'color_deltas': color_deltas,
            'sizes': sizes,
            'render_state': render_state
        })

    color_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba32_float,
        usage=(spy.TextureUsage.render_target |
               spy.TextureUsage.shader_resource |
               spy.TextureUsage.copy_source)
    )
    depth_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.d32_float,
        usage=spy.TextureUsage.depth_stencil
    )
    paint_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba32_float,
        usage=(spy.TextureUsage.render_target |
               spy.TextureUsage.shader_resource |
               spy.TextureUsage.copy_source)
    )
    color_view = color_image.create_view()
    depth_view = depth_image.create_view()
    paint_view = paint_image.create_view()

    pipeline = slang_device.create_render_pipeline(
        program=program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[
            spy.ColorTargetDesc({"format": color_image.format})
        ],
        depth_stencil=spy.DepthStencilDesc({
            "format": spy.Format.d32_float,
            "depth_test_enable": True,
            "depth_write_enable": True,
            "depth_func": spy.ComparisonFunc.less,
        }),
        rasterizer=spy.RasterizerDesc({
            "cull_mode": spy.CullMode.none
        }),
    )

    painterly_pipeline = slang_device.create_render_pipeline(
        program=painterly_program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[
            spy.ColorTargetDesc({
                "format": color_image.format,
                "enable_blend": True,
                "color": {
                    "src_factor": spy.BlendFactor.src_alpha,
                    "dst_factor": spy.BlendFactor.inv_src_alpha,
                    "op": spy.BlendOp.add,
                },
                "alpha": {
                    "src_factor": spy.BlendFactor.one,
                    "dst_factor": spy.BlendFactor.inv_src_alpha,
                    "op": spy.BlendOp.add,
                },
            })
        ],
        rasterizer=spy.RasterizerDesc({
            "cull_mode": spy.CullMode.none
        }),
    )

    render_pass_desc = spy.RenderPassDesc({
        'color_attachments': [
            spy.RenderPassColorAttachment({
                'view': color_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(\
                    scene.background[0],
                    scene.background[1], 
                    scene.background[2], 1.0),
            })
        ],
        'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
            'view': depth_view,
            'depth_load_op': spy.LoadOp.clear,
            'depth_store_op': spy.StoreOp.dont_care,
            'depth_clear_value': 1.0,
        }),
    })

    paint_pass_desc = spy.RenderPassDesc({
        'color_attachments': [
            spy.RenderPassColorAttachment({
                'view': paint_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(\
                    scene.background[0],
                    scene.background[1], 
                    scene.background[2], 1.0),
            })
        ],
    })

    clip_projection = np.array([
        [1 / (camera.s * a), 0, 0, 0],
        [0, 1 / camera.s, 0, 0],
        [0, 0, -1, -camera.z_near],
        [0, 0, -1, 0],
    ], dtype=np.float32)

    Kd_textures = [
        create_Kd_texture(slang_device,
                          mesh.material,
                          os.path.dirname(args.scene))
        for mesh in scene.meshes
    ]

    Kd_sampler = slang_device.create_sampler()

    brush_texture = create_brush_texture(slang_device, "final/brush_images")
    brush_sampler = slang_device.create_sampler()

    def render_frame(command_encoder, t):
        t = t % scene.duration
        # HW 2.7 TODO: compute cam_to_world and view matrix
        # remember to handle animation if keyframes exist
        if camera.transform_keyframes:
            cam_transforms = interpolate_transformation(camera.transform_keyframes, t)
            cam_to_world = final_scene.compose_transformations(cam_transforms)
        else:
            cam_to_world = camera.cam_to_world
                
        view_matrix = np.linalg.inv(cam_to_world)

        render_pass = command_encoder.begin_render_pass(render_pass_desc)

        mesh_matrices = []
        for mesh, gpu_mesh, Kd_texture in zip(scene.meshes, gpu_meshes, Kd_textures):
            # HW 2.7 TODO: compute the model matrix
            # remember to handle animation if keyframes exist
            if mesh.transform_keyframes:
                model_transforms = interpolate_transformation(mesh.transform_keyframes, t)
                model_matrix = final_scene.compose_transformations(model_transforms)
            else:
                model_matrix = mesh.model_matrix

            normal_matrix = np.linalg.inv(model_matrix[:3, :3]).T
            normal_matrix = np.asarray(normal_matrix, dtype=np.float32)

            MVP = clip_projection @ view_matrix @ model_matrix
            mesh_matrices.append((MVP, model_matrix, normal_matrix))

            root = render_pass.bind_pipeline(pipeline)
            cursor = spy.ShaderCursor(root)

            cursor.find_field("MVP").write(spy.float4x4(MVP))
            cursor.find_field("model_matrix").write(spy.float4x4(model_matrix))
            cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))
            cursor.find_field("vertices").write(gpu_mesh['vertices'])
            cursor.find_field("vertex_normals").write(gpu_mesh['vertex_normals'])
            cursor.find_field("vertex_uvs").write(gpu_mesh['vertex_uvs'])

            cursor.find_field("light_dir").write(spy.float3(scene.light_dir))
            cursor.find_field("light_color").write(spy.float3(scene.light_color))
            cursor.find_field("camera_position").write(
                spy.float3(cam_to_world[:3, 3]))

            cursor.find_field("Kd_texture").write(Kd_texture)
            cursor.find_field("Kd_sampler").write(Kd_sampler)
            cursor.find_field("Ks").write(spy.float3(mesh.material['Ks']))
            cursor.find_field("exponent").write(mesh.material['exponent'])

            render_pass.set_render_state(gpu_mesh['render_state'])
            render_pass.draw_indexed(spy.DrawArguments({
                "vertex_count": 3 * len(mesh.faces),
                "instance_count": 1,
                "start_index_location": 0,
            }))

        render_pass.end()

        paint_pass = command_encoder.begin_render_pass(paint_pass_desc)
        for gpu_particle, (MVP, model_matrix, normal_matrix) in zip(gpu_particles, mesh_matrices):
            root = paint_pass.bind_pipeline(painterly_pipeline)
            cursor = spy.ShaderCursor(root)

            cursor.find_field("MVP").write(spy.float4x4(MVP))
            cursor.find_field("model_matrix").write(spy.float4x4(model_matrix))
            cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))
            cursor.find_field("camera_position").write(
                spy.float3(cam_to_world[:3, 3]))
            cursor.find_field("positions").write(gpu_particle['positions'])
            cursor.find_field("normals").write(gpu_particle['normals'])
            cursor.find_field("brush_size").write(brush_size)
            cursor.find_field("image_size").write(spy.float2(width, height))
            cursor.find_field("reference_picture").write(color_image)
            cursor.find_field("color_deltas").write(gpu_particle['color_deltas'])
            cursor.find_field("sizes").write(gpu_particle['sizes'])
            cursor.find_field("brush_texture").write(brush_texture)
            cursor.find_field("brush_sampler").write(brush_sampler)
            paint_pass.set_render_state(gpu_particle['render_state'])
            paint_pass.draw(spy.DrawArguments({
                "vertex_count": 6 * gpu_particle['count'],
                "instance_count": 1,
                "start_vertex_location": 0,
            }))
        paint_pass.end()

    if args.output == None:
        app = window.App(slang_device, paint_image)
        vars = {'time': 0.0}
        def update(t, vars):
            vars['time'] = t
            return vars

        def render(command_encoder, vars, img):
            render_frame(command_encoder, vars['time'])

        app.run(vars, render, update)
    else:
        t = args.time % scene.duration if hasattr(args, 'time') else 0.0
        command_encoder = slang_device.create_command_encoder()
        render_frame(command_encoder, t)
        slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        image.save_png(args.output, paint_image.to_numpy())
