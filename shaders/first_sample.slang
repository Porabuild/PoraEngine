// The depth of each pixel's first sample, for later passes that read one number per pixel. Metal and Vulkan do this while
// they store the picture; DirectX 12 needs a pass for it.
Texture2DMS<float> depths : register(t0);
RWTexture2D<float> nearest : register(u0);

[shader("compute")]
[numthreads(8, 8, 1)]
void first_sample_cs(uint3 at : SV_DispatchThreadID) {
    nearest[at.xy] = depths.Load(int2(at.xy), 0);
}
