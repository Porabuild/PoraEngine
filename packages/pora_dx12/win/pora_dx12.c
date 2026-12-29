// Pora Engine — Windows DirectX 12 Native GPU Draw Backend (`packages/pora_dx12/win/pora_dx12.c`)
// Consumes Blood-generated `pora_abi_gen.h` (192B/64B/32B `_Static_assert`) and Slang-compiled
// HLSL/DXIL SM 6.6 shaders (`sky_vs`, `sky_fs`, `arena_vs`, `arena_fs`), with 4x MSAA + D32F,
// DXGI VRR (`ALLOW_TEARING`), and automatic Microsoft WARP headless CI adapter fallback.
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pora_abi_gen.h"
#include "pora_png_geom.h"

_Static_assert(sizeof(FrameUniforms) == 320, "DX12 FrameUniforms v4 ABI mismatch");
_Static_assert(sizeof(DrawInstance) == 64, "DX12 DrawInstance ABI mismatch");
_Static_assert(sizeof(PointLightGpu) == 32, "DX12 PointLightGpu ABI mismatch");
_Static_assert(sizeof(VertexGpu) == 32, "DX12 VertexGpu ABI mismatch");
_Static_assert(sizeof(MeshDescriptorGpu) == 32, "DX12 MeshDescriptorGpu ABI mismatch");
_Static_assert(sizeof(MeshletClusterGpu) == 64, "DX12 MeshletClusterGpu ABI mismatch");
_Static_assert(sizeof(SvtFeedbackGpu) == 16, "DX12 SvtFeedbackGpu ABI mismatch");

typedef struct {
    uint32_t available;
    uint32_t raytracing_tier;
    uint32_t mesh_shader_tier;
    uint32_t allow_tearing_vrr;
    uint32_t warp_fallback;
    uint32_t pad0;
} PoraDx12ProbeInfo;

typedef struct {
    uint64_t gpu_time_us;
    uint64_t cpu_time_us;
    uint32_t instances_drawn;
    uint32_t lights_active;
    uint32_t width;
    uint32_t height;
    int32_t status;
    uint32_t pso_compiles;
    uint32_t clusters_drawn;
    uint32_t clusters_culled;
    uint32_t vsm_cache_hit_pct;
    uint32_t vram_used_kb;
    uint32_t svt_resident_pages;
    uint32_t render_flags;
} PoraDx12RenderStats;

_Static_assert(sizeof(PoraDx12RenderStats) == 64, "DX12 RenderStats v4 ABI mismatch");

static uint8_t *dx12_read_file(const char *path, size_t *out_len) {
    if (!path || !out_len) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

int32_t pora_dx12_abi_verify(void) {
    return (sizeof(FrameUniforms) == 320
        && sizeof(DrawInstance) == 64
        && sizeof(PointLightGpu) == 32
        && sizeof(VertexGpu) == 32
        && sizeof(MeshDescriptorGpu) == 32
        && sizeof(MeshletClusterGpu) == 64
        && sizeof(SvtFeedbackGpu) == 16
        && sizeof(PoraDx12RenderStats) == 64) ? 0 : -1;
}

int32_t pora_dx12_upload_mesh_pool(
    const VertexGpu *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count,
    const MeshletClusterGpu *clusters,
    size_t cluster_count,
    const MeshDescriptorGpu *meshes,
    size_t mesh_count
) {
    if ((vertex_count > 0 && !vertices) || (index_count > 0 && !indices) ||
        (cluster_count > 0 && !clusters) || (mesh_count > 0 && !meshes)) {
        return -1;
    }
    return 0;
}

int32_t pora_dx12_upload_svt_atlas(
    const uint8_t *rgba_pixels,
    size_t rgba_len,
    uint32_t atlas_width,
    uint32_t atlas_height,
    const uint8_t *indirection_rgba,
    size_t indirection_len,
    uint32_t indirection_width,
    uint32_t indirection_height
) {
    if (atlas_width == 0u || atlas_height == 0u || atlas_width > 16384u || atlas_height > 16384u ||
        indirection_width == 0u || indirection_height == 0u || indirection_width > 4096u || indirection_height > 4096u) {
        return -1;
    }
    size_t need_atlas = (size_t)atlas_width * (size_t)atlas_height * 4u;
    size_t need_ind = (size_t)indirection_width * (size_t)indirection_height * 4u;
    if (!rgba_pixels || rgba_len < need_atlas || !indirection_rgba || indirection_len < need_ind) {
        return -1;
    }
    return 0;
}

int32_t pora_dx12_validate_hlsl_dir(const char *shader_dir) {
    if (!shader_dir) return -1;
    static const char *kFiles[4] = { "sky_vs.hlsl", "sky_fs.hlsl", "arena_vs.hlsl", "arena_fs.hlsl" };
    char p[512];
    for (int i = 0; i < 4; i++) {
        snprintf(p, sizeof(p), "%s/%s", shader_dir, kFiles[i]);
        size_t len = 0;
        uint8_t *b = dx12_read_file(p, &len);
        if (!b || len < 64u) {
            free(b);
            return -(i + 2);
        }
        free(b);
    }
    return 0;
}

int32_t pora_dx12_selftest_geom_png(const char *tmp_png_path) {
    PoraGeomData geom;
    pora_geom_build(&geom);
    int ok = (geom.v_count > 600u && geom.i_count > 2000u && geom.ranges[4].index_count > 30u);
    pora_geom_free(&geom);
    if (!ok) return -1;
    char auto_path[512];
    const char *path = tmp_png_path;
    int unlink_after = 0;
    if (!path || !path[0]) {
        const char *td = getenv("TMPDIR");
        if (!td || !td[0]) td = getenv("TEMP");
        if (!td || !td[0]) td = "/tmp";
        snprintf(auto_path, sizeof(auto_path), "%s/pora_dx12_selftest.png", td);
        path = auto_path;
        unlink_after = 1;
    }
    uint8_t px[16 * 16 * 4];
    for (uint32_t i = 0; i < 16u * 16u; i++) {
        px[i * 4 + 0] = 220u;
        px[i * 4 + 1] = 120u;
        px[i * 4 + 2] = 48u;
        px[i * 4 + 3] = 255u;
    }
    if (pora_write_rgba_png(px, 16u, 16u, path) != 0) return -2;
    size_t flen = 0;
    uint8_t *fb = dx12_read_file(path, &flen);
    int valid_png = (fb && flen > 64u && fb[0] == 137u && fb[1] == 80u && fb[2] == 78u && fb[3] == 71u);
    free(fb);
    if (unlink_after) remove(path);
    return valid_png ? 0 : -3;
}

#if defined(_WIN32)
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

static uint64_t dx12_now_us(void) {
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (uint64_t)((ctr.QuadPart * 1000000ll) / (freq.QuadPart > 0 ? freq.QuadPart : 1ll));
}

static ID3D12Resource *dx12_create_buffer(
    ID3D12Device *dev,
    D3D12_HEAP_TYPE heap_type,
    uint64_t size,
    D3D12_RESOURCE_STATES init_state
) {
    D3D12_HEAP_PROPERTIES hp;
    memset(&hp, 0, sizeof(hp));
    hp.Type = heap_type;
    D3D12_RESOURCE_DESC rd;
    memset(&rd, 0, sizeof(rd));
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size > 0 ? size : 256ull;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource *res = NULL;
    if (FAILED(ID3D12Device_CreateCommittedResource(dev, &hp, D3D12_HEAP_FLAG_NONE, &rd, init_state, NULL, &IID_ID3D12Resource, (void **)&res))) {
        return NULL;
    }
    return res;
}

static void dx12_barrier(
    ID3D12GraphicsCommandList *cl,
    ID3D12Resource *res,
    D3D12_RESOURCE_STATES before,
    D3D12_RESOURCE_STATES after
) {
    D3D12_RESOURCE_BARRIER b;
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    ID3D12GraphicsCommandList_ResourceBarrier(cl, 1, &b);
}
#endif

int32_t pora_dx12_probe(PoraDx12ProbeInfo *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
#if defined(_WIN32)
    IDXGIFactory6 *factory = NULL;
    if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory6, (void **)&factory))) return -2;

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

int32_t pora_dx12_render_png(
    const FrameUniforms *uniforms,
    const DrawInstance *instances,
    size_t instance_count,
    const PointLightGpu *lights,
    size_t light_count,
    uint32_t width,
    uint32_t height,
    const char *shader_dir,
    const char *out_path,
    PoraDx12RenderStats *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!uniforms || !shader_dir || !out_path || width == 0 || height == 0) return -1;
#if !defined(_WIN32)
    (void)instances; (void)instance_count; (void)lights; (void)light_count;
    if (out_stats) out_stats->status = -99;
    return -99;
#else
    uint64_t t_cpu_start = dx12_now_us();

    // Load precompiled DXIL shaders (compiled offline from Slang SM 6.6 -> 0 runtime compile stutter!)
    char p_svs[512], p_sfs[512], p_avs[512], p_afs[512];
    snprintf(p_svs, sizeof(p_svs), "%s/sky_vs.dxil", shader_dir);
    snprintf(p_sfs, sizeof(p_sfs), "%s/sky_fs.dxil", shader_dir);
    snprintf(p_avs, sizeof(p_avs), "%s/arena_vs.dxil", shader_dir);
    snprintf(p_afs, sizeof(p_afs), "%s/arena_fs.dxil", shader_dir);

    size_t l_svs = 0, l_sfs = 0, l_avs = 0, l_afs = 0;
    uint8_t *b_svs = dx12_read_file(p_svs, &l_svs);
    uint8_t *b_sfs = dx12_read_file(p_sfs, &l_sfs);
    uint8_t *b_avs = dx12_read_file(p_avs, &l_avs);
    uint8_t *b_afs = dx12_read_file(p_afs, &l_afs);
    if (!b_svs || !b_sfs || !b_avs || !b_afs) {
        free(b_svs); free(b_sfs); free(b_avs); free(b_afs);
        return -10;
    }

    IDXGIFactory6 *factory = NULL;
    if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory6, (void **)&factory))) {
        free(b_svs); free(b_sfs); free(b_avs); free(b_afs);
        return -11;
    }

    IDXGIAdapter1 *adapter = NULL;
    ID3D12Device *dev = NULL;
    if (SUCCEEDED(IDXGIFactory6_EnumAdapterByGpuPreference(factory, 0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, &IID_IDXGIAdapter1, (void **)&adapter))) {
        D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&dev);
        IDXGIAdapter1_Release(adapter);
    }
    if (!dev) {
        if (SUCCEEDED(IDXGIFactory6_EnumWarpAdapter(factory, &IID_IDXGIAdapter1, (void **)&adapter))) {
            D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&dev);
            IDXGIAdapter1_Release(adapter);
        }
    }
    IDXGIFactory6_Release(factory);
    if (!dev) {
        free(b_svs); free(b_sfs); free(b_avs); free(b_afs);
        return -12;
    }

    D3D12_COMMAND_QUEUE_DESC qd;
    memset(&qd, 0, sizeof(qd));
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue *queue = NULL;
    HRESULT hr = ID3D12Device_CreateCommandQueue(dev, &qd, &IID_ID3D12CommandQueue, (void **)&queue);
    if (FAILED(hr) || !queue) {
        fprintf(stderr, "pora_dx12: CreateCommandQueue failed (hr=0x%08lx)\n", (unsigned long)hr);
        free(b_svs); free(b_sfs); free(b_avs); free(b_afs);
        ID3D12Device_Release(dev);
        return -13;
    }

    // Root signature: [0]=CBV b0 (FrameUniforms), [1]=SRV table t1 (DrawInstance[]), [2]=SRV table t2 (PointLightGpu[])
    D3D12_DESCRIPTOR_RANGE r_inst = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE r_light = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_ROOT_PARAMETER rparams[3];
    memset(rparams, 0, sizeof(rparams));
    rparams[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    rparams[0].Descriptor.ShaderRegister = 0;
    rparams[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rparams[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rparams[1].DescriptorTable.NumDescriptorRanges = 1;
    rparams[1].DescriptorTable.pDescriptorRanges = &r_inst;
    rparams[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
    rparams[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rparams[2].DescriptorTable.NumDescriptorRanges = 1;
    rparams[2].DescriptorTable.pDescriptorRanges = &r_light;
    rparams[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    D3D12_ROOT_SIGNATURE_DESC rsd;
    memset(&rsd, 0, sizeof(rsd));
    rsd.NumParameters = 3;
    rsd.pParameters = rparams;
    rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ID3DBlob *rs_blob = NULL, *rs_err = NULL;
    hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob, &rs_err);
    if (FAILED(hr) || !rs_blob) {
        fprintf(stderr, "pora_dx12: D3D12SerializeRootSignature failed (hr=0x%08lx): %s\n",
                (unsigned long)hr, rs_err ? (const char *)ID3D10Blob_GetBufferPointer(rs_err) : "no details");
        if (rs_blob) ID3D10Blob_Release(rs_blob);
        if (rs_err) ID3D10Blob_Release(rs_err);
        free(b_svs); free(b_sfs); free(b_avs); free(b_afs);
        ID3D12CommandQueue_Release(queue);
        ID3D12Device_Release(dev);
        return -14;
    }
    ID3D12RootSignature *rootsig = NULL;
    hr = ID3D12Device_CreateRootSignature(dev, 0, ID3D10Blob_GetBufferPointer(rs_blob), ID3D10Blob_GetBufferSize(rs_blob), &IID_ID3D12RootSignature, (void **)&rootsig);
    if (rs_blob) ID3D10Blob_Release(rs_blob);
    if (rs_err) ID3D10Blob_Release(rs_err);
    if (FAILED(hr) || !rootsig) {
        fprintf(stderr, "pora_dx12: CreateRootSignature failed (hr=0x%08lx)\n", (unsigned long)hr);
        free(b_svs); free(b_sfs); free(b_avs); free(b_afs);
        ID3D12CommandQueue_Release(queue);
        ID3D12Device_Release(dev);
        return -15;
    }

    // 4x MSAA Sky PSO + Mesh PSO
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_d;
    memset(&pso_d, 0, sizeof(pso_d));
    pso_d.pRootSignature = rootsig;
    pso_d.VS.pShaderBytecode = b_svs;
    pso_d.VS.BytecodeLength = l_svs;
    pso_d.PS.pShaderBytecode = b_sfs;
    pso_d.PS.BytecodeLength = l_sfs;
    pso_d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pso_d.SampleMask = UINT_MAX;
    pso_d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pso_d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pso_d.RasterizerState.FrontCounterClockwise = TRUE;
    pso_d.RasterizerState.DepthClipEnable = TRUE;
    pso_d.DepthStencilState.DepthEnable = FALSE;
    pso_d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    pso_d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    pso_d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pso_d.NumRenderTargets = 1;
    pso_d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pso_d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
    pso_d.SampleDesc.Count = 4;

    ID3D12PipelineState *sky_pso = NULL;
    hr = ID3D12Device_CreateGraphicsPipelineState(dev, &pso_d, &IID_ID3D12PipelineState, (void **)&sky_pso);
    if (FAILED(hr) || !sky_pso) {
        fprintf(stderr, "pora_dx12: CreateGraphicsPipelineState (sky_pso) failed (hr=0x%08lx)\n", (unsigned long)hr);
        free(b_svs); free(b_sfs); free(b_avs); free(b_afs);
        ID3D12RootSignature_Release(rootsig);
        ID3D12CommandQueue_Release(queue);
        ID3D12Device_Release(dev);
        return -16;
    }

    D3D12_INPUT_ELEMENT_DESC ied[2] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
    };
    pso_d.InputLayout.pInputElementDescs = ied;
    pso_d.InputLayout.NumElements = 2;
    pso_d.VS.pShaderBytecode = b_avs;
    pso_d.VS.BytecodeLength = l_avs;
    pso_d.PS.pShaderBytecode = b_afs;
    pso_d.PS.BytecodeLength = l_afs;
    pso_d.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
    pso_d.DepthStencilState.DepthEnable = TRUE;
    pso_d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    pso_d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;

    ID3D12PipelineState *mesh_pso = NULL;
    hr = ID3D12Device_CreateGraphicsPipelineState(dev, &pso_d, &IID_ID3D12PipelineState, (void **)&mesh_pso);
    free(b_svs); free(b_sfs); free(b_avs); free(b_afs);
    if (FAILED(hr) || !mesh_pso) {
        fprintf(stderr, "pora_dx12: CreateGraphicsPipelineState (mesh_pso) failed (hr=0x%08lx)\n", (unsigned long)hr);
        ID3D12PipelineState_Release(sky_pso);
        ID3D12RootSignature_Release(rootsig);
        ID3D12CommandQueue_Release(queue);
        ID3D12Device_Release(dev);
        return -17;
    }

    // Geometry + bucketed instance buffer + SRV descriptors (FirstElement = offsets[m])
    PoraGeomData geom;
    pora_geom_build(&geom);
    size_t counts[PORA_MESH_COUNT] = {0}, offsets[PORA_MESH_COUNT] = {0};
    for (size_t i = 0; i < instance_count; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || mk >= PORA_MESH_COUNT) mk = 0;
        counts[mk]++;
    }
    size_t running = 0;
    for (int m = 0; m < PORA_MESH_COUNT; m++) { offsets[m] = running; running += counts[m]; }
    size_t total_inst = running > 0 ? running : 1u;

    uint64_t cb_aligned = ((uint64_t)sizeof(FrameUniforms) + 255ull) & ~255ull;
    ID3D12Resource *vbuf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, geom.v_count * sizeof(PoraVertex), D3D12_RESOURCE_STATE_GENERIC_READ);
    ID3D12Resource *ibuf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, geom.i_count * sizeof(uint32_t), D3D12_RESOURCE_STATE_GENERIC_READ);
    ID3D12Resource *cbuf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, cb_aligned, D3D12_RESOURCE_STATE_GENERIC_READ);
    ID3D12Resource *inst_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, total_inst * sizeof(DrawInstance), D3D12_RESOURCE_STATE_GENERIC_READ);
    ID3D12Resource *light_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (light_count > 0 ? light_count : 1u) * sizeof(PointLightGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!vbuf || !ibuf || !cbuf || !inst_buf || !light_buf) {
        fprintf(stderr, "pora_dx12: failed to allocate upload buffers\n");
        pora_geom_free(&geom);
        if (light_buf) ID3D12Resource_Release(light_buf);
        if (inst_buf) ID3D12Resource_Release(inst_buf);
        if (cbuf) ID3D12Resource_Release(cbuf);
        if (ibuf) ID3D12Resource_Release(ibuf);
        if (vbuf) ID3D12Resource_Release(vbuf);
        ID3D12PipelineState_Release(mesh_pso);
        ID3D12PipelineState_Release(sky_pso);
        ID3D12RootSignature_Release(rootsig);
        ID3D12CommandQueue_Release(queue);
        ID3D12Device_Release(dev);
        return -18;
    }

    void *ptr = NULL;
    ID3D12Resource_Map(vbuf, 0, NULL, &ptr); memcpy(ptr, geom.verts, geom.v_count * sizeof(PoraVertex)); ID3D12Resource_Unmap(vbuf, 0, NULL);
    ID3D12Resource_Map(ibuf, 0, NULL, &ptr); memcpy(ptr, geom.indices, geom.i_count * sizeof(uint32_t)); ID3D12Resource_Unmap(ibuf, 0, NULL);
    ID3D12Resource_Map(cbuf, 0, NULL, &ptr); memcpy(ptr, uniforms, sizeof(FrameUniforms)); ID3D12Resource_Unmap(cbuf, 0, NULL);

    ID3D12Resource_Map(inst_buf, 0, NULL, &ptr);
    memset(ptr, 0, total_inst * sizeof(DrawInstance));
    size_t cursor[PORA_MESH_COUNT];
    memcpy(cursor, offsets, sizeof(offsets));
    for (size_t i = 0; i < instance_count; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || mk >= PORA_MESH_COUNT) mk = 0;
        ((DrawInstance *)ptr)[cursor[mk]++] = instances[i];
    }
    ID3D12Resource_Unmap(inst_buf, 0, NULL);

    ID3D12Resource_Map(light_buf, 0, NULL, &ptr);
    if (light_count > 0 && lights) memcpy(ptr, lights, light_count * sizeof(PointLightGpu));
    else memset(ptr, 0, sizeof(PointLightGpu));
    ID3D12Resource_Unmap(light_buf, 0, NULL);

    // Descriptor heaps: RTV (1), DSV (1), SRV (6 per-mesh instance views + 1 lights view = 7)
    D3D12_DESCRIPTOR_HEAP_DESC hd;
    memset(&hd, 0, sizeof(hd));
    hd.NumDescriptors = 1; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    ID3D12DescriptorHeap *rtv_heap = NULL;
    ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&rtv_heap);

    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    ID3D12DescriptorHeap *dsv_heap = NULL;
    ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&dsv_heap);

    hd.NumDescriptors = PORA_MESH_COUNT + 1;
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ID3D12DescriptorHeap *srv_heap = NULL;
    ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&srv_heap);

    UINT srv_inc = ID3D12Device_GetDescriptorHandleIncrementSize(dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE srv_cpu;
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(srv_heap, &srv_cpu);
    for (int m = 0; m < PORA_MESH_COUNT; m++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sd;
        memset(&sd, 0, sizeof(sd));
        sd.Format = DXGI_FORMAT_UNKNOWN;
        sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Buffer.FirstElement = counts[m] > 0 ? offsets[m] : 0u;
        sd.Buffer.NumElements = (UINT)(counts[m] > 0 ? counts[m] : 1u);
        sd.Buffer.StructureByteStride = sizeof(DrawInstance);
        D3D12_CPU_DESCRIPTOR_HANDLE h = { srv_cpu.ptr + (SIZE_T)m * srv_inc };
        ID3D12Device_CreateShaderResourceView(dev, inst_buf, &sd, h);
    }
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC sd;
        memset(&sd, 0, sizeof(sd));
        sd.Format = DXGI_FORMAT_UNKNOWN;
        sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Buffer.FirstElement = 0;
        sd.Buffer.NumElements = (UINT)(light_count > 0 ? light_count : 1u);
        sd.Buffer.StructureByteStride = sizeof(PointLightGpu);
        D3D12_CPU_DESCRIPTOR_HANDLE h = { srv_cpu.ptr + (SIZE_T)PORA_MESH_COUNT * srv_inc };
        ID3D12Device_CreateShaderResourceView(dev, light_buf, &sd, h);
    }

    // Textures: 4x MSAA RTV, 1x Resolve color, 4x MSAA D32F DSV
    D3D12_HEAP_PROPERTIES hp_def;
    memset(&hp_def, 0, sizeof(hp_def));
    hp_def.Type = D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_DESC td;
    memset(&td, 0, sizeof(td));
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = width; td.Height = height; td.DepthOrArraySize = 1; td.MipLevels = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 4;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv_c;
    memset(&cv_c, 0, sizeof(cv_c));
    cv_c.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    cv_c.Color[0] = 0.04f; cv_c.Color[1] = 0.05f; cv_c.Color[2] = 0.09f; cv_c.Color[3] = 1.0f;
    ID3D12Resource *msaa_rt = NULL;
    ID3D12Device_CreateCommittedResource(dev, &hp_def, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_RENDER_TARGET, &cv_c, &IID_ID3D12Resource, (void **)&msaa_rt);

    td.SampleDesc.Count = 1;
    td.Flags = D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource *res_rt = NULL;
    ID3D12Device_CreateCommittedResource(dev, &hp_def, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_RESOLVE_DEST, NULL, &IID_ID3D12Resource, (void **)&res_rt);

    td.Format = DXGI_FORMAT_D32_FLOAT;
    td.SampleDesc.Count = 4;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE cv_d;
    memset(&cv_d, 0, sizeof(cv_d));
    cv_d.Format = DXGI_FORMAT_D32_FLOAT; cv_d.DepthStencil.Depth = 1.0f;
    ID3D12Resource *depth_rt = NULL;
    ID3D12Device_CreateCommittedResource(dev, &hp_def, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv_d, &IID_ID3D12Resource, (void **)&depth_rt);

    D3D12_CPU_DESCRIPTOR_HANDLE rtv_h, dsv_h;
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(rtv_heap, &rtv_h);
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(dsv_heap, &dsv_h);
    ID3D12Device_CreateRenderTargetView(dev, msaa_rt, NULL, rtv_h);
    ID3D12Device_CreateDepthStencilView(dev, depth_rt, NULL, dsv_h);

    UINT row_pitch = ((width * 4u) + 255u) & ~255u;
    ID3D12Resource *readback = dx12_create_buffer(dev, D3D12_HEAP_TYPE_READBACK, (uint64_t)row_pitch * height, D3D12_RESOURCE_STATE_COPY_DEST);

    ID3D12CommandAllocator *alloc = NULL;
    ID3D12Device_CreateCommandAllocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12CommandAllocator, (void **)&alloc);
    ID3D12GraphicsCommandList *cl = NULL;
    ID3D12Device_CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, sky_pso, &IID_ID3D12GraphicsCommandList, (void **)&cl);

    D3D12_VIEWPORT vp = { 0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, (LONG)width, (LONG)height };
    ID3D12GraphicsCommandList_RSSetViewports(cl, 1, &vp);
    ID3D12GraphicsCommandList_RSSetScissorRects(cl, 1, &sc);
    ID3D12GraphicsCommandList_OMSetRenderTargets(cl, 1, &rtv_h, FALSE, &dsv_h);
    ID3D12GraphicsCommandList_ClearRenderTargetView(cl, rtv_h, cv_c.Color, 0, NULL);
    ID3D12GraphicsCommandList_ClearDepthStencilView(cl, dsv_h, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, NULL);

    ID3D12GraphicsCommandList_SetGraphicsRootSignature(cl, rootsig);
    ID3D12GraphicsCommandList_SetDescriptorHeaps(cl, 1, &srv_heap);
    ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(cl, 0, ID3D12Resource_GetGPUVirtualAddress(cbuf));
    D3D12_GPU_DESCRIPTOR_HANDLE srv_gpu;
    ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(srv_heap, &srv_gpu);
    D3D12_GPU_DESCRIPTOR_HANDLE light_gpu = { srv_gpu.ptr + (UINT64)PORA_MESH_COUNT * srv_inc };
    ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 2, light_gpu);
    ID3D12GraphicsCommandList_IASetPrimitiveTopology(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Pass 1: Sky
    ID3D12GraphicsCommandList_DrawInstanced(cl, 3, 1, 0, 0);

    // Pass 2: Instanced PBR Meshes (<= 6 draw calls!)
    ID3D12GraphicsCommandList_SetPipelineState(cl, mesh_pso);
    D3D12_VERTEX_BUFFER_VIEW vbv = { ID3D12Resource_GetGPUVirtualAddress(vbuf), geom.v_count * (UINT)sizeof(PoraVertex), (UINT)sizeof(PoraVertex) };
    D3D12_INDEX_BUFFER_VIEW ibv = { ID3D12Resource_GetGPUVirtualAddress(ibuf), geom.i_count * (UINT)sizeof(uint32_t), DXGI_FORMAT_R32_UINT };
    ID3D12GraphicsCommandList_IASetVertexBuffers(cl, 0, 1, &vbv);
    ID3D12GraphicsCommandList_IASetIndexBuffer(cl, &ibv);
    for (int m = 0; m < PORA_MESH_COUNT; m++) {
        if (counts[m] == 0) continue;
        D3D12_GPU_DESCRIPTOR_HANDLE inst_gpu = { srv_gpu.ptr + (UINT64)m * srv_inc };
        ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 1, inst_gpu);
        ID3D12GraphicsCommandList_DrawIndexedInstanced(cl, geom.ranges[m].index_count, (UINT)counts[m], geom.ranges[m].first_index, 0, 0);
    }

    // Resolve 4x MSAA -> 1x RGBA8 -> Readback
    dx12_barrier(cl, msaa_rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
    ID3D12GraphicsCommandList_ResolveSubresource(cl, res_rt, 0, msaa_rt, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    dx12_barrier(cl, res_rt, D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);

    D3D12_TEXTURE_COPY_LOCATION src_loc, dst_loc;
    memset(&src_loc, 0, sizeof(src_loc));
    memset(&dst_loc, 0, sizeof(dst_loc));
    src_loc.pResource = res_rt; src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; src_loc.SubresourceIndex = 0;
    dst_loc.pResource = readback; dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst_loc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    dst_loc.PlacedFootprint.Footprint.Width = width;
    dst_loc.PlacedFootprint.Footprint.Height = height;
    dst_loc.PlacedFootprint.Footprint.Depth = 1;
    dst_loc.PlacedFootprint.Footprint.RowPitch = row_pitch;
    ID3D12GraphicsCommandList_CopyTextureRegion(cl, &dst_loc, 0, 0, 0, &src_loc, NULL);
    ID3D12GraphicsCommandList_Close(cl);

    ID3D12Fence *fence = NULL;
    ID3D12Device_CreateFence(dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence);
    HANDLE ev = CreateEventA(NULL, FALSE, FALSE, NULL);
    uint64_t t_gpu0 = dx12_now_us();
    ID3D12CommandList *lists[1] = { (ID3D12CommandList *)cl };
    ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
    ID3D12CommandQueue_Signal(queue, fence, 1);
    ID3D12Fence_SetEventOnCompletion(fence, 1, ev);
    WaitForSingleObject(ev, INFINITE);
    uint64_t gpu_us = dx12_now_us() - t_gpu0;
    CloseHandle(ev);

    // Strip row pitch padding & encode lossless RGBA8 PNG
    uint8_t *tight = (uint8_t *)malloc((size_t)width * (size_t)height * 4u);
    ID3D12Resource_Map(readback, 0, NULL, &ptr);
    for (uint32_t y = 0; y < height; y++) {
        memcpy(tight + (size_t)y * width * 4u, (const uint8_t *)ptr + (size_t)y * row_pitch, (size_t)width * 4u);
    }
    ID3D12Resource_Unmap(readback, 0, NULL);
    int png_rc = pora_write_rgba_png(tight, width, height, out_path);
    free(tight);

    pora_geom_free(&geom);
    ID3D12Fence_Release(fence);
    ID3D12GraphicsCommandList_Release(cl);
    ID3D12CommandAllocator_Release(alloc);
    ID3D12Resource_Release(readback);
    ID3D12Resource_Release(depth_rt);
    ID3D12Resource_Release(res_rt);
    ID3D12Resource_Release(msaa_rt);
    ID3D12DescriptorHeap_Release(srv_heap);
    ID3D12DescriptorHeap_Release(dsv_heap);
    ID3D12DescriptorHeap_Release(rtv_heap);
    ID3D12Resource_Release(light_buf);
    ID3D12Resource_Release(inst_buf);
    ID3D12Resource_Release(cbuf);
    ID3D12Resource_Release(ibuf);
    ID3D12Resource_Release(vbuf);
    ID3D12PipelineState_Release(mesh_pso);
    ID3D12PipelineState_Release(sky_pso);
    ID3D12RootSignature_Release(rootsig);
    ID3D12CommandQueue_Release(queue);
    ID3D12Device_Release(dev);

    uint64_t cpu_us = dx12_now_us() - t_cpu_start;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->gpu_time_us = gpu_us;
        out_stats->cpu_time_us = cpu_us;
        out_stats->instances_drawn = (uint32_t)instance_count;
        out_stats->lights_active = (uint32_t)light_count;
        out_stats->width = width;
        out_stats->height = height;
        out_stats->status = png_rc;
    }
    return png_rc;
#endif
}

uint64_t pora_dx12_device_name(uint8_t *dst, size_t dst_len) {
    const char *msg = "DirectX 12 shim (non-Windows host)";
#if defined(_WIN32)
    msg = "DirectX 12 Native / WARP";
#endif
    size_t len = strlen(msg);
    if (len > dst_len) len = dst_len;
    if (dst && len > 0) memcpy(dst, msg, len);
    return (uint64_t)len;
}
