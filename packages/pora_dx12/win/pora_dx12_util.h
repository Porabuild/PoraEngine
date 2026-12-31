// What the renderer of the demo (`pora_dx12.c`) and that of new games (`pora_dx12_game.c`) both need.
#ifndef PORA_DX12_UTIL_H
#define PORA_DX12_UTIL_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pora_shader_dir.h"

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

static ID3D12Resource *dx12_create_buffer_ex(
    ID3D12Device *dev,
    D3D12_HEAP_TYPE heap_type,
    uint64_t size,
    D3D12_RESOURCE_FLAGS flags,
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
    rd.Flags = flags;
    ID3D12Resource *res = NULL;
    if (FAILED(ID3D12Device_CreateCommittedResource(dev, &hp, D3D12_HEAP_FLAG_NONE, &rd, init_state, NULL, &IID_ID3D12Resource, (void **)&res))) {
        return NULL;
    }
    return res;
}

static ID3D12Resource *dx12_create_buffer(
    ID3D12Device *dev,
    D3D12_HEAP_TYPE heap_type,
    uint64_t size,
    D3D12_RESOURCE_STATES init_state
) {
    return dx12_create_buffer_ex(dev, heap_type, size, D3D12_RESOURCE_FLAG_NONE, init_state);
}

static int dx12_upload_buf(ID3D12Resource *res, const void *src, size_t bytes) {
    if (!res) return -1;
    void *ptr = NULL;
    if (FAILED(ID3D12Resource_Map(res, 0, NULL, &ptr)) || !ptr) return -2;
    if (src) memcpy(ptr, src, bytes);
    else memset(ptr, 0, bytes);
    ID3D12Resource_Unmap(res, 0, NULL);
    return 0;
}

static ID3D12Resource *dx12_create_tex2d(
    ID3D12Device *dev,
    uint32_t w,
    uint32_t h,
    DXGI_FORMAT fmt,
    UINT samples,
    D3D12_RESOURCE_FLAGS flags,
    D3D12_RESOURCE_STATES init_state,
    const D3D12_CLEAR_VALUE *cv
) {
    D3D12_HEAP_PROPERTIES hp;
    memset(&hp, 0, sizeof(hp));
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td;
    memset(&td, 0, sizeof(td));
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = fmt;
    td.SampleDesc.Count = samples;
    td.Flags = flags;
    ID3D12Resource *res = NULL;
    if (FAILED(ID3D12Device_CreateCommittedResource(dev, &hp, D3D12_HEAP_FLAG_NONE, &td, init_state, cv, &IID_ID3D12Resource, (void **)&res))) {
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
    if (!res || before == after) return;
    D3D12_RESOURCE_BARRIER b;
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    ID3D12GraphicsCommandList_ResourceBarrier(cl, 1, &b);
}

static void dx12_uav_barrier(ID3D12GraphicsCommandList *cl, ID3D12Resource *res) {
    D3D12_RESOURCE_BARRIER b;
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    ID3D12GraphicsCommandList_ResourceBarrier(cl, 1, &b);
}

static void dx12_srv_tlas(
    ID3D12Device *dev,
    D3D12_GPU_VIRTUAL_ADDRESS tlas_va,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sd;
    memset(&sd, 0, sizeof(sd));
    sd.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.RaytracingAccelerationStructure.Location = tlas_va;
    ID3D12Device_CreateShaderResourceView(dev, NULL, &sd, h);
}

static D3D12_STATIC_SAMPLER_DESC dx12_linear_clamp_sampler(UINT reg, D3D12_SHADER_VISIBILITY vis) {
    D3D12_STATIC_SAMPLER_DESC s;
    memset(&s, 0, sizeof(s));
    s.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    s.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.MipLODBias = 0.0f;
    s.MaxAnisotropy = 1;
    s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    s.BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK;
    s.MinLOD = 0.0f;
    s.MaxLOD = D3D12_FLOAT32_MAX;
    s.ShaderRegister = reg;
    s.RegisterSpace = 0;
    s.ShaderVisibility = vis;
    return s;
}

static int dx12_create_rootsig(ID3D12Device *dev, const D3D12_ROOT_SIGNATURE_DESC *rsd, ID3D12RootSignature **out_rs) {
    ID3DBlob *rs_blob = NULL, *rs_err = NULL;
    HRESULT hr = D3D12SerializeRootSignature(rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob, &rs_err);
    if (FAILED(hr) || !rs_blob) {
        if (rs_err) {
            fprintf(stderr, "pora_dx12: D3D12SerializeRootSignature failed: %.*s\n",
                    (int)ID3D10Blob_GetBufferSize(rs_err), (const char *)ID3D10Blob_GetBufferPointer(rs_err));
            ID3D10Blob_Release(rs_err);
        }
        if (rs_blob) ID3D10Blob_Release(rs_blob);
        return -1;
    }
    hr = ID3D12Device_CreateRootSignature(
        dev, 0, ID3D10Blob_GetBufferPointer(rs_blob), ID3D10Blob_GetBufferSize(rs_blob),
        &IID_ID3D12RootSignature, (void **)out_rs
    );
    ID3D10Blob_Release(rs_blob);
    if (rs_err) ID3D10Blob_Release(rs_err);
    return (SUCCEEDED(hr) && *out_rs != NULL) ? 0 : -2;
}

static int dx12_create_compute_pso(
    ID3D12Device *dev,
    ID3D12RootSignature *rs,
    const uint8_t *code,
    size_t len,
    ID3D12PipelineState **out_pso
) {
    if (!rs || !code || len == 0) return -1;
    D3D12_COMPUTE_PIPELINE_STATE_DESC cpd;
    memset(&cpd, 0, sizeof(cpd));
    cpd.pRootSignature = rs;
    cpd.CS.pShaderBytecode = code;
    cpd.CS.BytecodeLength = len;
    HRESULT hr = ID3D12Device_CreateComputePipelineState(dev, &cpd, &IID_ID3D12PipelineState, (void **)out_pso);
    return (SUCCEEDED(hr) && *out_pso != NULL) ? 0 : -2;
}

static void dx12_srv_buf(
    ID3D12Device *dev,
    ID3D12Resource *res,
    UINT first_elem,
    UINT num_elems,
    UINT stride,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sd;
    memset(&sd, 0, sizeof(sd));
    sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Buffer.FirstElement = first_elem;
    sd.Buffer.NumElements = num_elems > 0 ? num_elems : 1u;
    sd.Buffer.StructureByteStride = stride;
    ID3D12Device_CreateShaderResourceView(dev, res, &sd, h);
}

static void dx12_srv_tex2d(
    ID3D12Device *dev,
    ID3D12Resource *res,
    DXGI_FORMAT fmt,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sd;
    memset(&sd, 0, sizeof(sd));
    sd.Format = fmt;
    sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Texture2D.MipLevels = 1;
    ID3D12Device_CreateShaderResourceView(dev, res, &sd, h);
}

static void dx12_uav_buf(
    ID3D12Device *dev,
    ID3D12Resource *res,
    UINT num_elems,
    UINT stride,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud;
    memset(&ud, 0, sizeof(ud));
    ud.Format = DXGI_FORMAT_UNKNOWN;
    ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    ud.Buffer.FirstElement = 0;
    ud.Buffer.NumElements = num_elems > 0 ? num_elems : 1u;
    ud.Buffer.StructureByteStride = stride;
    ID3D12Device_CreateUnorderedAccessView(dev, res, NULL, &ud, h);
}

static void dx12_uav_tex2d(
    ID3D12Device *dev,
    ID3D12Resource *res,
    DXGI_FORMAT fmt,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud;
    memset(&ud, 0, sizeof(ud));
    ud.Format = fmt;
    ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    ud.Texture2D.MipSlice = 0;
    ID3D12Device_CreateUnorderedAccessView(dev, res, NULL, &ud, h);
}

static uint8_t *dx12_load_dxil(const char *shader_dir, const char *name, size_t *out_len) {
    char p[PORA_SHADER_PATH_CAP + 64];
    snprintf(p, sizeof(p), "%s/%s", shader_dir, name);
    uint8_t *bytes = dx12_read_file(p, out_len);
    if (!bytes || *out_len == 0u) {
        free(bytes);
        pora_gpu_error_set("shader missing or empty: %s", p);
        return NULL;
    }
    return bytes;
}

#endif

#endif
