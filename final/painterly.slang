// https://www.eecs.umich.edu/courses/eecs498-2/papers/meier96.pdf
/*
create particles to represent geometry
for each frame of animation
    create reference pictures using geometry, surface
        attributes, and lighting
    transform particles based on animation parameters
    sort particles by distance from viewpoint
    for each particle, starting with furthest from viewpoint
    transform particle to screen space
    determine brush stroke attributes from
        reference pictures or particles and randomly
        perturb them based on user-selected parameters
    composite brush stroke into paint buffer
    end (for each particle)
end (for each frame)

a large part of this is done in the python files
*/

StructuredBuffer<float3> positions;
StructuredBuffer<float3> normals;
uniform float4x4 MVP;
uniform float4x4 model_matrix;
uniform float3x3 normal_matrix;
uniform float3 camera_position;
uniform float2 image_size;
StructuredBuffer<float> angles;
StructuredBuffer<float> aspect_ratios;
StructuredBuffer<float3> color_deltas;
StructuredBuffer<float> sizes;
Texture2D<float4> reference_picture;
Texture2D<float4> blurred_picture;
StructuredBuffer<uint> color_blur;

SamplerState brush_sampler;

Texture2DArray<float4> brush_textures;
StructuredBuffer<uint> brush_indices;

struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float3 color : TEXCOORD3;
    nointerpolation uint brush_index : TEXCOORD4;
};

static const float2 corners[6] = {
    float2(-1, -1), float2(1, -1), float2(1, 1),
    float2(-1, -1), float2(1,  1), float2(-1, 1)
};

// for now each particle is drawn as a rectangle made of two triangles
[shader("vertex")]
VertexOutput vertex_main(uint vid : SV_VertexID) {
    VertexOutput output;

    uint stroke_id = vid / 6;

    float3 p = positions[stroke_id];
    float3 n = normals[stroke_id];
    float2 corner = corners[vid % 6];

    float3 world_position = mul(model_matrix, float4(p, 1.0)).xyz;
    float3 world_normal = mul(normal_matrix, n);

    float4 clip = mul(MVP, float4(p, 1.0));

    float2 perspective_coordinate = clip.xy / clip.w;
    float2 screen_uv = float2(0.5 + 0.5 * perspective_coordinate.x, 0.5 - 0.5 * perspective_coordinate.y);

    float stroke_size = sizes[stroke_id];
    float2 center_pixel = screen_uv * image_size;

    float angle = angles[stroke_id];
    float2 dir = float2(cos(angle), sin(angle));

    float aspect = aspect_ratios[stroke_id];
    float2 perp = float2(-dir.y, dir.x);
    float root_aspect = sqrt(aspect);
    float half_len = 0.5 * stroke_size * root_aspect;
    float half_wid = 0.5 * stroke_size / root_aspect;

    // quote unquote antialiasing
    const int N = 5;
    const float frac = 0.6;
    float3 color_sum = float3(0.0);
    float weight_sum = 0.0;
    for (int iy = 0; iy < N; iy++) {
        for (int ix = 0; ix < N; ix++) {
            // maps [0, N-1] to [-0.5*frac, +0.5*frac] of stroke_size
            float2 multi = (float2(ix, iy) / float(N - 1) - 0.5) * frac;
            float2 offset = multi.x * (2.0 * half_len) * dir + multi.y * (2.0 * half_wid) * perp;
            int2 pixel = clamp(
                int2(center_pixel + float2(offset.x, -offset.y)),
                int2(0, 0),
                int2(image_size) - 1
            );

            float4 refr = reference_picture.Load(int3(pixel, 0));
            if (color_blur[stroke_id] != 0) {
                refr.rgb = blurred_picture.Load(int3(pixel, 0)).rgb;
            }
            color_sum += refr.rgb * refr.a;
            weight_sum += refr.a;
        }
    }
    clip.xy += (corner.x * half_len * dir + corner.y * half_wid * perp) * (2.0 / image_size) * clip.w;

    float3 base_color = float3(0.0);
    if (weight_sum <= 0.0) {
        clip = float4(2.0, 2.0, 2.0, 1.0);
    } else {
        base_color = color_sum / weight_sum;
    }

    // Cull the back facing ones. commented out for now
    // meier says to not do this and I think I agree with her
    if (dot(world_normal, camera_position - world_position) <= 0.0) {
        //clip = float4(2.0, 2.0, 2.0, 1.0);
    }
    // I tried experimenting with culling but having strokes fade into
    // view as Meier suggests. I didn't particularly like the look of
    // it, so I got rid of it. 

    output.position = clip;
    output.world_position = world_position;
    output.world_normal = world_normal;
    output.uv = float2(0.5 + 0.5 * corner.x, 0.5 - 0.5 * corner.y); // send to [0,1]
    output.color = saturate(base_color + color_deltas[stroke_id]);
    output.brush_index = brush_indices[stroke_id];

    return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
    return float4(input.color, brush_textures.Sample(brush_sampler, float3(input.uv, float(input.brush_index))).a);
}