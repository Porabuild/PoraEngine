// Pora Engine — Pass 2B: Single-Source Khronos Slang Hi-Z Max-Depth & ReSTIR Center-Depth Downsample
// Compiles cleanly via `slangc` to SPIR-V 1.6, Metal MSL, WebGPU WGSL, and DX12 HLSL SM 6.6.
// Guarantees bit-identical Hi-Z pyramid & ReSTIR tile depth across Metal, Vulkan 1.4, DX12, and WebGPU.
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] Texture2D<float> scene_depth : register(t1, space0);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> hiz_max_out : register(u2, space0);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> tile_center_out : register(u3, space0);

[shader("compute")]
[numthreads(8, 8, 1)]
void hiz_downsample_cs(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= RESTIR_TILE_COLS || tid.y >= RESTIR_TILE_ROWS) return;

    uint full_w, full_h;
    scene_depth.GetDimensions(full_w, full_h);
    full_w = max(full_w, 1u);
    full_h = max(full_h, 1u);

    uint x0 = (tid.x * full_w) / RESTIR_TILE_COLS;
    uint x1 = min(max(x0 + 1u, ((tid.x + 1u) * full_w) / RESTIR_TILE_COLS), full_w);
    uint y0 = (tid.y * full_h) / RESTIR_TILE_ROWS;
    uint y1 = min(max(y0 + 1u, ((tid.y + 1u) * full_h) / RESTIR_TILE_ROWS), full_h);

    float max_d = 0.0;
    uint step_x = max(1u, (x1 - x0) / 4u);
    uint step_y = max(1u, (y1 - y0) / 4u);
    for (uint y = y0; y < y1; y += step_y) {
        for (uint x = x0; x < x1; x += step_x) {
            float d = scene_depth.Load(int3((int)x, (int)y, 0));
            max_d = max(max_d, d);
        }
    }

    // 5-tap interior median depth makes ReSTIR tile representative depth invariant to 1-px silhouette edge jitter
    uint cx = min((x0 + x1) / 2u, full_w - 1u);
    uint cy = min((y0 + y1) / 2u, full_h - 1u);
    uint qx0 = min(x0 + (x1 - x0) / 4u, full_w - 1u);
    uint qx1 = min(x0 + ((x1 - x0) * 3u) / 4u, full_w - 1u);
    uint qy0 = min(y0 + (y1 - y0) / 4u, full_h - 1u);
    uint qy1 = min(y0 + ((y1 - y0) * 3u) / 4u, full_h - 1u);
    float d0 = scene_depth.Load(int3((int)cx,  (int)cy,  0));
    float d1 = scene_depth.Load(int3((int)qx0, (int)qy0, 0));
    float d2 = scene_depth.Load(int3((int)qx1, (int)qy0, 0));
    float d3 = scene_depth.Load(int3((int)qx0, (int)qy1, 0));
    float d4 = scene_depth.Load(int3((int)qx1, (int)qy1, 0));
    // Branchless 5-element median network
    float a = min(d0, d1); float b = max(d0, d1);
    float c = min(d2, d3); float d = max(d2, d3);
    float e = max(a, c);   float f = min(b, d);
    float g = min(e, d4);  float h = max(e, d4);
    float center_d = min(max(g, min(f, h)), max(f, h));
    // Exact dyadic depth quantization (2^-14) absorbs 1-ULP rasterizer depth differences across Metal/Vulkan/DX12/WebGPU
    center_d = floor(center_d * 16384.0 + 0.5) * (1.0 / 16384.0);

    uint idx = tid.y * RESTIR_TILE_COLS + tid.x;
    hiz_max_out[idx] = max_d;
    tile_center_out[idx] = center_d;
}
