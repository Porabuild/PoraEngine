// Flames, mist and light in a picture with traced light: `flat_layer.slang` with baked noise.
#define PORA_BAKED_NOISE 1
#define PORA_SMALL_DEPTH 1
#include "pora_common.slang"

// See `arena_traced.slang`; zero without the denoiser
struct Shake { float4 shake; };
[[vk::binding(15, 0)]] ConstantBuffer<Shake> now : register(b15, space0);

#include "flat_layer.slang"
