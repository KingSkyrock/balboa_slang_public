Texture2D<float4> reference_picture;
uniform float2 image_size;
uniform int radius;
uniform float3 background;

struct VertexOutput {
    float4 position : SV_Position;
};

[shader("vertex")]
VertexOutput vertex_main(uint vid : SV_VertexID) {
    VertexOutput output;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    output.position = float4(uv * 2.0 - 1.0, 0.5, 1.0);
    return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
    int2 pixel = int2(input.position.xy);
    if (reference_picture.Load(int3(pixel, 0)).a <= 0.0) {
        return float4(background, 1.0);
    }

    const int N = 15; // arbitrary
    float3 color_sum = float3(0.0);
    float weight_sum = 0.0;
    for (int iy = 0; iy < N; iy++) {
        for (int ix = 0; ix < N; ix++) {
            float2 offset = (float2(ix, iy) / float(N - 1) - 0.5) * 2.0 * radius;
            int2 sample_pixel = clamp(pixel + int2(offset), int2(0, 0), int2(image_size) - 1);
            float4 refr = reference_picture.Load(int3(sample_pixel, 0));
            color_sum += refr.rgb * refr.a;
            weight_sum += refr.a;
        }
    }
    return float4(color_sum / weight_sum, 1.0);
}
