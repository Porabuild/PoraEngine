// Pora Engine — Windows DirectX 12 Native Backend Shim (packages/pora_dx12/win/pora_dx12.c)
// Consumes Blood-generated `shaders/pora_abi_gen.h` directly; supports DXR 1.2, Mesh Shaders,
// DXGI VRR (`DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING`), and WARP headless CI adapter fallback.
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "pora_abi_gen.h"

_Static_assert(sizeof(FrameUniforms) == 192, "DX12 FrameUniforms ABI mismatch");
_Static_assert(sizeof(DrawInstance) == 64, "DX12 DrawInstance ABI mismatch");
_Static_assert(sizeof(PointLightGpu) == 32, "DX12 PointLightGpu ABI mismatch");

typedef struct {
    uint32_t available;
    uint32_t raytracing_tier;
    uint32_t mesh_shader_tier;
    uint32_t allow_tearing_vrr;
    uint32_t warp_fallback;
    uint32_t pad0;
} PoraDx12ProbeInfo;

#if defined(_WIN32)
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#endif

int32_t pora_dx12_abi_verify(void) {
    return (sizeof(FrameUniforms) == 192 && sizeof(DrawInstance) == 64 && sizeof(PointLightGpu) == 32) ? 0 : -1;
}

int32_t pora_dx12_probe(PoraDx12ProbeInfo *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
#if defined(_WIN32)
    IDXGIFactory6 *factory = NULL;
    if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory6, (void **)&factory))) return -2;

    // Query VRR / FreeSync / G-Sync windowed tearing capability
    BOOL tearing = FALSE;
    IDXGIFactory5 *f5 = NULL;
    if (SUCCEEDED(IDXGIFactory6_QueryInterface(factory, &IID_IDXGIFactory5, (void **)&f5))) {
        if (SUCCEEDED(IDXGIFactory5_CheckFeatureSupport(f5, DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing)))) {
            out->allow_tearing_vrr = tearing ? 1u : 0u;
        }
        IDXGIFactory5_Release(f5);
    }

    IDXGIAdapter1 *adapter = NULL;
    ID3D12Device *device = NULL;
    if (SUCCEEDED(IDXGIFactory6_EnumAdapterByGpuPreference(factory, 0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, &IID_IDXGIAdapter1, (void **)&adapter))) {
        if (SUCCEEDED(D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&device))) {
            out->available = 1u;
        }
        IDXGIAdapter1_Release(adapter);
    }
    if (!device) {
        if (SUCCEEDED(IDXGIFactory6_EnumWarpAdapter(factory, &IID_IDXGIAdapter1, (void **)&adapter))) {
            if (SUCCEEDED(D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&device))) {
                out->available = 1u;
                out->warp_fallback = 1u;
            }
            IDXGIAdapter1_Release(adapter);
        }
    }
    if (device) {
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 opt5;
        memset(&opt5, 0, sizeof(opt5));
        if (SUCCEEDED(ID3D12Device_CheckFeatureSupport(device, D3D12_FEATURE_D3D12_OPTIONS5, &opt5, sizeof(opt5)))) {
            out->raytracing_tier = (uint32_t)opt5.RaytracingTier;
        }
        D3D12_FEATURE_DATA_D3D12_OPTIONS7 opt7;
        memset(&opt7, 0, sizeof(opt7));
        if (SUCCEEDED(ID3D12Device_CheckFeatureSupport(device, D3D12_FEATURE_D3D12_OPTIONS7, &opt7, sizeof(opt7)))) {
            out->mesh_shader_tier = (uint32_t)opt7.MeshShaderTier;
        }
        ID3D12Device_Release(device);
    }
    IDXGIFactory6_Release(factory);
    return out->available ? 0 : -3;
#else
    return -99;
#endif
}
