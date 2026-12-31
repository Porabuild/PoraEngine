// New games on Windows (`packages/pora_gpu`): the same passes as `pora_metal.m` draws for them on a Mac, with the same
// shaders. Fast lighting: the sun's shadow, then the picture. Rich lighting: also what every lamp sees, how open each
// place is, bounced light, bloom and tone mapping. Traced lighting (`pora_dx12_rays.h`): rays instead of shadow pictures.
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32)
#include <math.h>
#include "pora_abi_gen.h"
#include "pora_dx12_util.h"
#include "pora_png_geom.h"
#include "pora_turn.h"
#include <dxgidebug.h>
#include <xinput.h>

typedef struct { float center_half[4], turn_round[4], color[4]; uint32_t art_first, art_w, art_h, mirrored; } FlatQuad;
typedef struct { uint32_t tile, mesh, first, count; } LampDraw;
_Static_assert(sizeof(FlatQuad) == 64 && sizeof(LampDraw) == 16, "must match FlatQuadGpu and LampDrawGpu in Blood");

#define RING             2u    // pictures the CPU may be ahead of the GPU
#define SETS             512u  // of descriptors, for each picture
#define VIEWS            40u   // t0 to t39 and u0 to u39 in each set
#define SUN_PX           2048u
#define LAMP_TILE_PX     512u
#define LAMP_COLS        4u
#define LAMP_ROWS        6u
#define BOUNCE_TILES     56u   // `LAMP_TILES` + `SUN_TILES` in `scene_rich.slang`
#define BLOOM_MIPS       5u
#define MAX_INSTANCES    4096u
#define MAX_LIGHTS       1024u
#define MAX_BONES        4096u

#define FLAGS_ALWAYS     (1u | 2u | 512u | 1024u | 8192u) // `PORA_FLAG_*` in `pora_common.slang`: meshes, sun shadow, skinning, fast preset
#define FLAGS_RICH       (8u | 16u)

#define STATE_READ       (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
#define STATE_WRITE      D3D12_RESOURCE_STATE_UNORDERED_ACCESS
#define HDR              DXGI_FORMAT_R16G16B16A16_FLOAT
#define SDR              DXGI_FORMAT_R8G8B8A8_UNORM

typedef struct { ID3D12Resource *res; D3D12_RESOURCE_STATES state; uint32_t w, h; uint64_t bytes; } Res;
typedef struct { ID3D12Resource *res; uint8_t *mem; uint64_t size, used; } Upload;
// Where data for one picture lies: its address, and for a table of descriptors its buffer and first element
typedef struct { D3D12_GPU_VIRTUAL_ADDRESS va; ID3D12Resource *res; uint32_t first; void *mem; } Piece;

typedef struct {
    ID3D12CommandAllocator *alloc;
    Upload up;
    uint64_t fence;
    uint32_t sets, trash_count;
    ID3D12Resource *trash[512]; // what the GPU may still read
} Slot;

enum { P_SHADOW, P_DEPTH, P_LAMP, P_MESH_FAST, P_MESH_RICH, P_SKY_FAST, P_SKY_RICH, P_POST, P_FLAT, P_EFFECTS, P_MESH_TRACED, P_EFFECTS_TRACED, P_COUNT };
enum { C_BOUNCE, C_OPEN, C_OPEN_BLUR, C_BLOOM_DOWN, C_BLOOM_UP, C_FIRST_SAMPLE, C_NOISE, C_POSE, C_PROBE, C_TRACE, C_AROUND, C_MIRROR, C_REMEMBER, C_SMOOTH, C_COUNT };
enum { RTV_COLOR_MS, RTV_FAST_MS, RTV_HDR, RTV_OUT, RTV_COUNT };
enum { DSV_SCENE, DSV_MS, DSV_SHADOW, DSV_COUNT };

#include "pora_dx12_rays.h"

typedef struct {
    uint32_t w, h;
    // `depth` is drawn at one sample (rich); `near_depth` is the first sample of the picture's own depth (fast, traced)
    Res depth, near_depth, depth_ms, color_ms, fast_ms, hdr, open[2], down[BLOOM_MIPS], bloom[BLOOM_MIPS - 1u], out;
    ID3D12Resource *readback;
    uint32_t pitch;
    RayTargets rays;
} Targets;

typedef struct {
    bool ready, failed;
    char name[128];
    bool software;
    IDXGIFactory6 *factory;
    ID3D12Device5 *dev;
    ID3D12CommandQueue *queue;
    ID3D12Fence *fence;
    HANDLE done;
    uint64_t fence_count, frames;
    ID3D12GraphicsCommandList4 *cl;
    Slot slots[RING], *slot;
    ID3D12DescriptorHeap *views, *rtvs, *dsvs;
    uint32_t view_step, rtv_step, dsv_step;
    D3D12_CPU_DESCRIPTOR_HANDLE views_cpu, rtv0, dsv0;
    D3D12_GPU_DESCRIPTOR_HANDLE views_gpu;
    ID3D12QueryHeap *times;
    ID3D12Resource *times_back;
    // With `instances` in the table of views, and as an address that changes with every mesh
    ID3D12RootSignature *root_table, *root_draw;
    ID3D12PipelineState *draw[P_COUNT], *run[C_COUNT];

    Res vbuf, ibuf, skin, art, sun_lamps, sun_only, bounce;
    uint32_t vertex_count, index_count, mesh_count, skin_count;
    MeshDescriptorGpu meshes[PORA_MAX_MESH_SLOTS];
    SkinWeightGpu *weights;
    bool skin_changed;
    BoneMatGpu bones[MAX_BONES];
    uint32_t bone_count, ray_meshes[PORA_MAX_MESH_SLOTS], ray_mesh_count;
    FlatQuad *quads;
    size_t quad_count, quad_cap, effect_count, art_count;
    LampDraw *lamp_draws;
    DrawInstance *lamp_insts;
    size_t lamp_draw_count, lamp_draw_cap, lamp_inst_count, lamp_inst_cap;
    Targets t;
    Rays rays;
} Ctx;

static Ctx g;

// ---------------------------------------------------------------------------------------------------------------------
// Memory

static bool ok(HRESULT hr, const char *what) {
    if (SUCCEEDED(hr)) return true;
    HRESULT gone = g.dev ? ID3D12Device5_GetDeviceRemovedReason(g.dev) : S_OK;
    if (gone != S_OK) pora_gpu_error_set("%s: the graphics card stopped (0x%08lx)", what, (unsigned long)gone);
    else pora_gpu_error_set("%s failed (0x%08lx)", what, (unsigned long)hr);
    return false;
}

static D3D12_CPU_DESCRIPTOR_HANDLE rtv(uint32_t i) { return (D3D12_CPU_DESCRIPTOR_HANDLE){ g.rtv0.ptr + (SIZE_T)i * g.rtv_step }; }
static D3D12_CPU_DESCRIPTOR_HANDLE dsv(uint32_t i) { return (D3D12_CPU_DESCRIPTOR_HANDLE){ g.dsv0.ptr + (SIZE_T)i * g.dsv_step }; }

// Let go when the GPU is done with the picture that is being drawn
static void drop(Res *r) {
    if (!r->res) return;
    if (g.slot && g.slot->trash_count < 512u) g.slot->trash[g.slot->trash_count++] = r->res;
    else ID3D12Resource_Release(r->res);
    *r = (Res){0};
}

static bool make_buffer(Res *r, uint64_t bytes, bool writable, D3D12_RESOURCE_STATES state) {
    drop(r);
    bytes = (bytes + 255u) & ~255ull;
    r->res = dx12_create_buffer_ex((ID3D12Device *)g.dev, D3D12_HEAP_TYPE_DEFAULT, bytes, writable ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE, state);
    r->state = state;
    r->bytes = r->res ? bytes : 0u;
    if (!r->res) pora_gpu_error_set("the graphics card has no memory for %llu bytes", (unsigned long long)bytes);
    return r->res != NULL;
}

// Keeps a buffer that is large enough
static bool need_buffer(Res *r, uint64_t bytes, D3D12_RESOURCE_STATES state) { return r->bytes >= bytes || make_buffer(r, bytes + bytes / 2u, true, state); }

static bool make_picture(Res *r, uint32_t w, uint32_t h, DXGI_FORMAT format, uint32_t samples, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_CLEAR_VALUE cv = { .Format = format };
    bool depth = (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0u;
    if (depth) { cv.Format = DXGI_FORMAT_D32_FLOAT; cv.DepthStencil.Depth = 1.0f; }
    else if (samples > 1u && format == HDR) { cv.Color[0] = 0.02f; cv.Color[1] = 0.03f; cv.Color[2] = 0.06f; }
    bool target = depth || (flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0u;
    *r = (Res){ dx12_create_tex2d((ID3D12Device *)g.dev, w, h, format, samples, flags, state, target ? &cv : NULL), state, w, h, 0u };
    if (!r->res) pora_gpu_error_set("the graphics card has no memory for a picture of %ux%u", w, h);
    return r->res != NULL;
}

static void to(Res *r, D3D12_RESOURCE_STATES state) {
    dx12_barrier((ID3D12GraphicsCommandList *)g.cl, r->res, r->state, state);
    r->state = state;
}

// Everything written so far can be read
static void settle(void) { dx12_uav_barrier((ID3D12GraphicsCommandList *)g.cl, NULL); }

// Memory for data of this picture. `align` may be any number, such as the size of an element.
static Piece piece(const void *src, uint64_t bytes, uint64_t align) {
    Upload *u = &g.slot->up;
    uint64_t at = (u->used + align - 1u) / align * align;
    if (!u->res || at + bytes > u->size) {
        uint64_t size = u->size * 2u > bytes * 2u ? u->size * 2u : bytes * 2u;
        if (size < (8u << 20)) size = 8u << 20;
        Res old = { .res = u->res };
        drop(&old);
        *u = (Upload){ .res = dx12_create_buffer((ID3D12Device *)g.dev, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_STATE_GENERIC_READ), .size = size };
        void *mem = NULL;
        if (!u->res || FAILED(ID3D12Resource_Map(u->res, 0, &(D3D12_RANGE){0}, &mem))) {
            pora_gpu_error_set("no memory for %llu bytes of a picture", (unsigned long long)size);
            *u = (Upload){0};
            return (Piece){0};
        }
        u->mem = mem;
        at = 0u;
    }
    u->used = at + bytes;
    if (src && bytes > 0u) memcpy(u->mem + at, src, bytes);
    return (Piece){ ID3D12Resource_GetGPUVirtualAddress(u->res) + at, u->res, (uint32_t)(at / align), u->mem + at };
}

// ---------------------------------------------------------------------------------------------------------------------
// Sending work

// Windows calls this at once, so that a message is there even when it ends the program
static void CALLBACK on_checked(D3D12_MESSAGE_CATEGORY category, D3D12_MESSAGE_SEVERITY severity, D3D12_MESSAGE_ID id, LPCSTR text, void *context) {
    (void)category; (void)context;
    // When the program ends Windows lists what it still holds: the device stays until then on purpose
    static bool over;
    over |= strncmp(text, "Process is terminating", 22u) == 0;
    if (over || severity > D3D12_MESSAGE_SEVERITY_WARNING) return;
    fprintf(stderr, "D3D12 %s %d: %s\n", severity == D3D12_MESSAGE_SEVERITY_WARNING ? "warning" : "error", (int)id, text);
    fflush(stderr);
}

static bool wait_for(uint64_t fence) {
    if (ID3D12Fence_GetCompletedValue(g.fence) < fence) {
        if (!ok(ID3D12Fence_SetEventOnCompletion(g.fence, fence, g.done), "waiting for the graphics card")) return false;
        WaitForSingleObject(g.done, INFINITE);
    }
    return ok(ID3D12Device5_GetDeviceRemovedReason(g.dev), "drawing");
}

// Until the queue is empty. Showing a picture adds work after the picture's own fence, so this needs a new one.
static bool wait_idle(void) { return ok(ID3D12CommandQueue_Signal(g.queue, g.fence, ++g.fence_count), "waiting for the graphics card") && wait_for(g.fence_count); }

static bool send(void) {
    if (!ok(ID3D12GraphicsCommandList4_Close(g.cl), "recording a picture")) return false;
    ID3D12CommandList *lists[1] = { (ID3D12CommandList *)g.cl };
    ID3D12CommandQueue_ExecuteCommandLists(g.queue, 1, lists);
    return ok(ID3D12CommandQueue_Signal(g.queue, g.fence, ++g.fence_count), "sending a picture");
}

static void bind_all(void) {
    ID3D12GraphicsCommandList4_SetDescriptorHeaps(g.cl, 1, &g.views);
}

// Starts a list of work in the next slot, once the GPU has finished what was in it
static bool begin(void) {
    g.slot = &g.slots[g.frames++ % RING];
    if (!wait_for(g.slot->fence)) return false;
    for (uint32_t i = 0; i < g.slot->trash_count; i++) ID3D12Resource_Release(g.slot->trash[i]);
    g.slot->trash_count = g.slot->sets = 0u;
    g.slot->up.used = 0u;
    if (!ok(ID3D12CommandAllocator_Reset(g.slot->alloc), "starting a picture") || !ok(ID3D12GraphicsCommandList4_Reset(g.cl, g.slot->alloc, NULL), "starting a picture")) return false;
    bind_all();
    return true;
}

static bool end(void) {
    if (!send()) return false;
    g.slot->fence = g.fence_count;
    return true;
}

// Windows stops a graphics card that works on one thing for two seconds, so long work goes out in parts
static bool part(void) {
    if (!send() || !ok(ID3D12GraphicsCommandList4_Reset(g.cl, g.slot->alloc, NULL), "drawing a part")) return false;
    bind_all();
    return true;
}

// A buffer with content that stays
static bool fill_buffer(Res *r, const void *src, uint64_t bytes, uint64_t whole, D3D12_RESOURCE_STATES state) {
    if (!make_buffer(r, whole, false, D3D12_RESOURCE_STATE_COMMON)) return false;
    Piece p = piece(NULL, r->bytes, 256u);
    if (!p.mem) return false;
    memcpy(p.mem, src, bytes);
    memset((uint8_t *)p.mem + bytes, 0, r->bytes - bytes);
    ID3D12GraphicsCommandList4_CopyBufferRegion(g.cl, r->res, 0, p.res, (uint64_t)p.first * 256u, r->bytes);
    r->state = D3D12_RESOURCE_STATE_COPY_DEST;
    to(r, state);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Views: every pass gets a set of its own

typedef struct { D3D12_CPU_DESCRIPTOR_HANDLE cpu; D3D12_GPU_DESCRIPTOR_HANDLE gpu; } Set;

static Set new_set(void) {
    uint32_t at = ((uint32_t)(g.slot - g.slots) * SETS + g.slot->sets % SETS) * VIEWS * 2u;
    if (++g.slot->sets > SETS) pora_gpu_error_set("a picture has more than %u passes", SETS);
    return (Set){ { g.views_cpu.ptr + (SIZE_T)at * g.view_step }, { g.views_gpu.ptr + (UINT64)at * g.view_step } };
}
static D3D12_CPU_DESCRIPTOR_HANDLE view(Set s, uint32_t i) { return (D3D12_CPU_DESCRIPTOR_HANDLE){ s.cpu.ptr + (SIZE_T)i * g.view_step }; }

static void see_format(Set s, uint32_t t, Res *r, DXGI_FORMAT format) { dx12_srv_tex2d((ID3D12Device *)g.dev, r->res, format, view(s, t)); }
static void see(Set s, uint32_t t, Res *r) { see_format(s, t, r, HDR); }
static void see_depth(Set s, uint32_t t, Res *r) { see_format(s, t, r, DXGI_FORMAT_R32_FLOAT); }
static void write_to(Set s, uint32_t u, Res *r) { dx12_uav_tex2d((ID3D12Device *)g.dev, r->res, HDR, view(s, VIEWS + u)); }
static void read_buf(Set s, uint32_t t, ID3D12Resource *res, uint32_t first, uint64_t count, uint32_t stride) { dx12_srv_buf((ID3D12Device *)g.dev, res, first, (uint32_t)count, stride, view(s, t)); }
static void read_piece(Set s, uint32_t t, Piece p, uint64_t count, uint32_t stride) { read_buf(s, t, p.res, p.first, count, stride); }
static void write_buf(Set s, uint32_t u, Res *r, uint32_t stride) { dx12_uav_buf((ID3D12Device *)g.dev, r->res, (uint32_t)(r->bytes / stride), stride, view(s, VIEWS + u)); }

// The order of the root parameters in `make_root`
enum { ROOT_UNIFORMS, ROOT_PARAMS, ROOT_NUMBERS, ROOT_READ, ROOT_WRITE, ROOT_INSTANCES };

static void run_begin(uint32_t program) {
    ID3D12GraphicsCommandList4_SetComputeRootSignature(g.cl, g.root_table);
    ID3D12GraphicsCommandList4_SetPipelineState(g.cl, g.run[program]);
}
static void run(uint32_t program, Set s, D3D12_GPU_VIRTUAL_ADDRESS uniforms, uint32_t x, uint32_t y, uint32_t z) {
    run_begin(program);
    ID3D12GraphicsCommandList4_SetComputeRootConstantBufferView(g.cl, ROOT_UNIFORMS, uniforms);
    ID3D12GraphicsCommandList4_SetComputeRootDescriptorTable(g.cl, ROOT_READ, s.gpu);
    ID3D12GraphicsCommandList4_SetComputeRootDescriptorTable(g.cl, ROOT_WRITE, (D3D12_GPU_DESCRIPTOR_HANDLE){ s.gpu.ptr + (UINT64)VIEWS * g.view_step });
    ID3D12GraphicsCommandList4_Dispatch(g.cl, x, y, z);
}

static void draw_begin(bool per_mesh, Set s, D3D12_GPU_VIRTUAL_ADDRESS uniforms) {
    ID3D12GraphicsCommandList4_SetGraphicsRootSignature(g.cl, per_mesh ? g.root_draw : g.root_table);
    ID3D12GraphicsCommandList4_SetGraphicsRootConstantBufferView(g.cl, ROOT_UNIFORMS, uniforms);
    ID3D12GraphicsCommandList4_SetGraphicsRootDescriptorTable(g.cl, ROOT_READ, s.gpu);
    ID3D12GraphicsCommandList4_IASetPrimitiveTopology(g.cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
}

static void draw_into(const D3D12_CPU_DESCRIPTOR_HANDLE *color, const D3D12_CPU_DESCRIPTOR_HANDLE *depth, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    ID3D12GraphicsCommandList4_OMSetRenderTargets(g.cl, color ? 1u : 0u, color, FALSE, depth);
    D3D12_VIEWPORT v = { (float)x, (float)y, (float)w, (float)h, 0.0f, 1.0f };
    D3D12_RECT r = { (LONG)x, (LONG)y, (LONG)(x + w), (LONG)(y + h) };
    ID3D12GraphicsCommandList4_RSSetViewports(g.cl, 1, &v);
    ID3D12GraphicsCommandList4_RSSetScissorRects(g.cl, 1, &r);
}

static void draw_mesh(uint32_t mesh, D3D12_GPU_VIRTUAL_ADDRESS instances, uint32_t count) {
    ID3D12GraphicsCommandList4_SetGraphicsRootShaderResourceView(g.cl, ROOT_INSTANCES, instances);
    ID3D12GraphicsCommandList4_DrawIndexedInstanced(g.cl, g.meshes[mesh].index_count, count, g.meshes[mesh].first_index, 0, 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// Start

static bool make_root(bool per_mesh, ID3D12RootSignature **out) {
    D3D12_DESCRIPTOR_RANGE read[2] = {
        { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, per_mesh ? 1u : VIEWS, 0u, 0u, 0u },
        { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, VIEWS - 2u, 2u, 0u, 2u },
    }, write = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, VIEWS, 0u, 0u, 0u };
    D3D12_ROOT_PARAMETER p[6] = {
        [ROOT_UNIFORMS] = { .ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV, .Descriptor = { 0u, 0u } },
        [ROOT_PARAMS] = { .ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV, .Descriptor = { 13u, 0u } },
        [ROOT_NUMBERS] = { .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, .Constants = { 15u, 0u, 4u } },
        [ROOT_READ] = { .ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, .DescriptorTable = { per_mesh ? 2u : 1u, read } },
        [ROOT_WRITE] = { .ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, .DescriptorTable = { 1u, &write } },
        [ROOT_INSTANCES] = { .ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV, .Descriptor = { 1u, 0u } },
    };
    D3D12_STATIC_SAMPLER_DESC samplers[2] = { dx12_linear_clamp_sampler(4u, D3D12_SHADER_VISIBILITY_ALL), dx12_linear_clamp_sampler(5u, D3D12_SHADER_VISIBILITY_ALL) };
    samplers[1].AddressU = samplers[1].AddressV = samplers[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    D3D12_ROOT_SIGNATURE_DESC d = { per_mesh ? 6u : 5u, p, 2u, samplers, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT };
    if (dx12_create_rootsig((ID3D12Device *)g.dev, &d, out) == 0) return true;
    pora_gpu_error_set("a root signature failed");
    return false;
}

typedef struct { const char *vs, *ps; DXGI_FORMAT color; uint32_t samples; bool per_mesh, depth_write, cull, blend; } DrawKind;
static const DrawKind DRAWS[P_COUNT] = {
    [P_SHADOW]         = { "vsm_depth_vs", NULL, DXGI_FORMAT_UNKNOWN, 1u, true, true, true, false },
    [P_DEPTH]          = { "arena_vs", NULL, DXGI_FORMAT_UNKNOWN, 1u, true, true, true, false },
    [P_LAMP]           = { "lamp_vs", NULL, DXGI_FORMAT_UNKNOWN, 1u, true, true, false, false },
    [P_MESH_FAST]      = { "arena_vs", "arena_esports_fs", SDR, 4u, true, true, true, false },
    [P_MESH_RICH]      = { "arena_vs", "arena_esports_fs", HDR, 4u, true, true, true, false },
    [P_SKY_FAST]       = { "sky_vs", "sky_fs", SDR, 4u, true, false, false, false },
    [P_SKY_RICH]       = { "sky_vs", "sky_fs", HDR, 4u, true, false, false, false },
    [P_POST]           = { "post_agx_vs", "post_agx_fs", SDR, 1u, false, false, false, false },
    [P_FLAT]           = { "flat_vs", "flat_fs", SDR, 1u, false, false, false, true },
    [P_EFFECTS]        = { "flat_vs", "flat_fs", HDR, 1u, false, false, false, true },
    [P_MESH_TRACED]    = { "arena_traced.arena_vs", "arena_traced.arena_esports_fs", HDR, 4u, true, true, true, false },
    [P_EFFECTS_TRACED] = { "flat_traced.flat_vs", "flat_traced.flat_fs", HDR, 1u, false, false, false, true },
};
static const char *const RUNS[C_COUNT] = {
    [C_BOUNCE] = "bounce_points_cs", [C_OPEN] = "occlusion_cs", [C_OPEN_BLUR] = "occlusion_blur_cs", [C_BLOOM_DOWN] = "bloom_downsample_cs", [C_BLOOM_UP] = "bloom_upsample_cs",
    [C_FIRST_SAMPLE] = "first_sample_cs", [C_NOISE] = "scene_traced.noise_cs", [C_POSE] = "scene_traced.pose_cs", [C_PROBE] = "scene_traced.probe_cs", [C_TRACE] = "scene_traced.trace_cs",
    [C_AROUND] = "scene_traced.around_cs", [C_MIRROR] = "scene_traced.mirror_cs", [C_REMEMBER] = "scene_traced.remember_cs", [C_SMOOTH] = "scene_traced.smooth_cs",
};

static uint8_t *load_program(const char *dir, const char *name, size_t *len) {
    char file[128];
    snprintf(file, sizeof(file), "%s.dxil", name);
    uint8_t *program = dx12_load_dxil(dir, file, len);
    if (!program) {
        pora_gpu_error_clear();
        pora_gpu_error_set("%s/%s is missing. Shaders for Windows are built on Windows: run scripts/compile_shaders.sh in the engine folder there and copy its out/shaders/*.dxil", dir, file);
    }
    return program;
}

static bool make_draw(const char *dir, uint32_t i) {
    const DrawKind *k = &DRAWS[i];
    size_t vl = 0u, pl = 0u;
    uint8_t *vs = load_program(dir, k->vs, &vl), *ps = k->ps ? load_program(dir, k->ps, &pl) : NULL;
    bool made = false;
    if (vs && (ps || !k->ps)) {
        static const D3D12_INPUT_ELEMENT_DESC in[2] = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        };
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {
            .pRootSignature = k->per_mesh ? g.root_draw : g.root_table, .VS = { vs, vl }, .PS = { ps, pl }, .SampleMask = UINT_MAX, .InputLayout = { in, 2u },
            .PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, .SampleDesc = { k->samples, 0u },
        };
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = k->cull ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_NONE;
        d.RasterizerState.FrontCounterClockwise = TRUE;
        d.RasterizerState.DepthClipEnable = TRUE;
        if (i == P_SHADOW) {
            d.RasterizerState.DepthBias = 1;
            d.RasterizerState.DepthBiasClamp = 0.01f;
            d.RasterizerState.SlopeScaledDepthBias = 1.75f;
        }
        d.BlendState.RenderTarget[0] = (D3D12_RENDER_TARGET_BLEND_DESC){
            k->blend, FALSE, D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_OP_ADD,
            D3D12_LOGIC_OP_NOOP, D3D12_COLOR_WRITE_ENABLE_ALL,
        };
        if (k->per_mesh) {
            d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            d.DepthStencilState.DepthEnable = TRUE;
            d.DepthStencilState.DepthWriteMask = k->depth_write ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        }
        if (k->ps) { d.NumRenderTargets = 1u; d.RTVFormats[0] = k->color; }
        made = SUCCEEDED(ID3D12Device5_CreateGraphicsPipelineState(g.dev, &d, &IID_ID3D12PipelineState, (void **)&g.draw[i]));
        if (!made) pora_gpu_error_set("the graphics card refused the programs %s and %s", k->vs, k->ps ? k->ps : "none");
    }
    free(vs);
    free(ps);
    return made;
}

static bool make_run(const char *dir, uint32_t i) {
    size_t len = 0u;
    uint8_t *cs = load_program(dir, RUNS[i], &len);
    if (!cs) return false;
    bool made = dx12_create_compute_pso((ID3D12Device *)g.dev, g.root_table, cs, len, &g.run[i]) == 0;
    if (!made) pora_gpu_error_set("the graphics card refused the program %s", RUNS[i]);
    free(cs);
    return made;
}

static bool make_heap(D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t count, ID3D12DescriptorHeap **out) {
    D3D12_DESCRIPTOR_HEAP_DESC d = { type, count, type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0u };
    return ok(ID3D12Device5_CreateDescriptorHeap(g.dev, &d, &IID_ID3D12DescriptorHeap, (void **)out), "creating descriptors");
}

static bool make_device(void) {
    const char *debug = getenv("PORA_DX12_DEBUG");
    // 1 checks every call, 2 also what the programs read and write on the graphics card (very slow)
    bool checked = debug && (debug[0] == '1' || debug[0] == '2');
    if (checked) {
        ID3D12Debug *layer = NULL;
        // Whoever asks for the checks must not believe that they ran
        if (!ok(D3D12GetDebugInterface(&IID_ID3D12Debug, (void **)&layer), "PORA_DX12_DEBUG needs the Windows feature Graphics Tools, which")) return false;
        ID3D12Debug_EnableDebugLayer(layer);
        ID3D12Debug1 *deep = NULL;
        if (debug[0] == '2') {
            if (!ok(ID3D12Debug_QueryInterface(layer, &IID_ID3D12Debug1, (void **)&deep), "PORA_DX12_DEBUG=2")) return false;
            ID3D12Debug1_SetEnableGPUBasedValidation(deep, TRUE);
            ID3D12Debug1_Release(deep);
        }
        ID3D12Debug_Release(layer);
    }
    if (!ok(CreateDXGIFactory1(&IID_IDXGIFactory6, (void **)&g.factory), "starting DXGI")) return false;
    IDXGIAdapter1 *card = NULL;
    for (uint32_t i = 0; !g.dev && SUCCEEDED(IDXGIFactory6_EnumAdapterByGpuPreference(g.factory, i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, &IID_IDXGIAdapter1, (void **)&card)); i++) {
        DXGI_ADAPTER_DESC1 d;
        IDXGIAdapter1_GetDesc1(card, &d);
        // Windows draws without a graphics card too, but slowly; `device_name` says so
        bool software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0u || (d.VendorId == 0x1414u && d.DeviceId == 0x8Cu); // Microsoft Basic Render Driver, not always flagged
        if (!software && SUCCEEDED(D3D12CreateDevice((IUnknown *)card, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device5, (void **)&g.dev)))
            WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, g.name, sizeof(g.name) - 1, NULL, NULL);
        IDXGIAdapter1_Release(card);
    }
    if (!g.dev && SUCCEEDED(IDXGIFactory6_EnumWarpAdapter(g.factory, &IID_IDXGIAdapter1, (void **)&card))) {
        if (SUCCEEDED(D3D12CreateDevice((IUnknown *)card, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device5, (void **)&g.dev))) {
            g.software = true;
            snprintf(g.name, sizeof(g.name), "WARP (no graphics card: drawn by the processor)");
        }
        IDXGIAdapter1_Release(card);
    }
    if (!g.dev) { pora_gpu_error_set("no graphics card with DirectX 12"); return false; }
    if (checked) {
        ID3D12InfoQueue1 *messages = NULL; // stays for as long as the device does
        DWORD cookie = 0u;
        if (!ok(ID3D12Device5_QueryInterface(g.dev, &IID_ID3D12InfoQueue1, (void **)&messages), "PORA_DX12_DEBUG needs Windows 11, which")
            || !ok(ID3D12InfoQueue1_RegisterMessageCallback(messages, on_checked, D3D12_MESSAGE_CALLBACK_FLAG_NONE, NULL, &cookie), "PORA_DX12_DEBUG")) return false;
    }
    D3D12_FEATURE_DATA_SHADER_MODEL model = { D3D_SHADER_MODEL_6_6 };
    if (FAILED(ID3D12Device5_CheckFeatureSupport(g.dev, D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model))) || model.HighestShaderModel < D3D_SHADER_MODEL_6_6) {
        pora_gpu_error_set("%s cannot run shader model 6.6; a newer driver may help", g.name);
        return false;
    }
    return true;
}

static bool start(void) {
    char dir[PORA_SHADER_PATH_CAP];
    if (!pora_resolve_shader_dir("out/shaders", dir, sizeof(dir)) || !make_device()) return false;
    D3D12_COMMAND_QUEUE_DESC qd = { .Type = D3D12_COMMAND_LIST_TYPE_DIRECT };
    if (!ok(ID3D12Device5_CreateCommandQueue(g.dev, &qd, &IID_ID3D12CommandQueue, (void **)&g.queue), "creating a queue")
        || !ok(ID3D12Device5_CreateFence(g.dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&g.fence), "creating a fence")) return false;
    g.done = CreateEventW(NULL, FALSE, FALSE, NULL);
    for (uint32_t i = 0; i < RING; i++)
        if (!ok(ID3D12Device5_CreateCommandAllocator(g.dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12CommandAllocator, (void **)&g.slots[i].alloc), "creating an allocator")) return false;
    if (!ok(ID3D12Device5_CreateCommandList(g.dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.slots[0].alloc, NULL, &IID_ID3D12GraphicsCommandList4, (void **)&g.cl), "creating a list")) return false;
    ID3D12GraphicsCommandList4_Close(g.cl);

    if (!make_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, RING * SETS * VIEWS * 2u, &g.views) || !make_heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, RTV_COUNT, &g.rtvs)
        || !make_heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, DSV_COUNT, &g.dsvs)) return false;
    g.view_step = ID3D12Device5_GetDescriptorHandleIncrementSize(g.dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    g.rtv_step = ID3D12Device5_GetDescriptorHandleIncrementSize(g.dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    g.dsv_step = ID3D12Device5_GetDescriptorHandleIncrementSize(g.dev, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(g.views, &g.views_cpu);
    ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(g.views, &g.views_gpu);
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(g.rtvs, &g.rtv0);
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(g.dsvs, &g.dsv0);
    // Passes leave out what their programs never read
    Set s = { g.views_cpu, g.views_gpu };
    Res none = {0};
    for (uint32_t i = 0; i < RING * SETS * VIEWS * 2u; i++) {
        if (i / VIEWS % 2u == 0u) see_format(s, i, &none, SDR);
        else dx12_uav_tex2d((ID3D12Device *)g.dev, NULL, HDR, view(s, i));
    }

    D3D12_QUERY_HEAP_DESC td = { D3D12_QUERY_HEAP_TYPE_TIMESTAMP, RING * 2u, 0u };
    if (!ok(ID3D12Device5_CreateQueryHeap(g.dev, &td, &IID_ID3D12QueryHeap, (void **)&g.times), "creating timers")) return false;
    g.times_back = dx12_create_buffer((ID3D12Device *)g.dev, D3D12_HEAP_TYPE_READBACK, RING * 16u, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!g.times_back || !make_root(false, &g.root_table) || !make_root(true, &g.root_draw)) return false;

    // Inline ray tracing in any program; older hardware has only the kind with programs of its own
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 rays = {0};
    g.rays.able = SUCCEEDED(ID3D12Device5_CheckFeatureSupport(g.dev, D3D12_FEATURE_D3D12_OPTIONS5, &rays, sizeof(rays))) && rays.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1;
    for (uint32_t i = 0; i < P_COUNT; i++) if ((g.rays.able || i < P_MESH_TRACED) && !make_draw(dir, i)) return false;
    for (uint32_t i = 0; i < C_COUNT; i++) if ((g.rays.able || i < C_NOISE) && !make_run(dir, i)) return false;
    for (uint32_t i = 0; i < MAX_BONES; i++) g.bones[i] = (BoneMatGpu){ .row0 = { 1.0f, 0.0f, 0.0f, 0.0f }, .row1 = { 0.0f, 1.0f, 0.0f, 0.0f }, .row2 = { 0.0f, 0.0f, 1.0f, 0.0f } };
    return true;
}

// Whether there is a graphics card to draw with. The first failure stays, with its reason.
static bool here(void) {
    if (!g.ready && !g.failed) {
        pora_gpu_error_clear();
        g.ready = start();
        g.failed = !g.ready;
    }
    return g.ready;
}

// ---------------------------------------------------------------------------------------------------------------------
// What games send

static uint64_t hash_bytes(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = data;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

int32_t pora_dx12_game_upload_mesh_pool(const VertexGpu *vertices, size_t vertex_count, const uint32_t *indices, size_t index_count, const void *clusters, size_t cluster_count,
                                        const MeshDescriptorGpu *meshes, size_t mesh_count) {
    (void)clusters; (void)cluster_count;
    if (!here()) return -99;
    if (mesh_count > PORA_MAX_MESH_SLOTS || vertex_count == 0u || index_count == 0u || !vertices || !indices || !meshes) return -1;
    for (size_t m = 0; m < mesh_count; m++)
        if ((uint64_t)meshes[m].first_index + meshes[m].index_count > index_count || (uint64_t)meshes[m].first_vertex + meshes[m].vertex_count > vertex_count) return -2;
    const D3D12_RESOURCE_STATES read = STATE_READ | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_INDEX_BUFFER;
    if (!begin() || !fill_buffer(&g.vbuf, vertices, vertex_count * sizeof(VertexGpu), vertex_count * sizeof(VertexGpu), read)
        || !fill_buffer(&g.ibuf, indices, index_count * sizeof(uint32_t), index_count * sizeof(uint32_t), read) || !end()) return -8;
    memcpy(g.meshes, meshes, mesh_count * sizeof(*meshes));
    g.vertex_count = (uint32_t)vertex_count;
    g.index_count = (uint32_t)index_count;
    g.mesh_count = (uint32_t)mesh_count;
    g.skin_changed = true;
    for (size_t m = 0; m < mesh_count; m++) {
        uint64_t h = hash_bytes(14695981039346656037ull, &meshes[m], sizeof(*meshes));
        const VertexGpu *v = vertices + meshes[m].first_vertex;
        for (uint32_t k = 0; k < 8u && meshes[m].vertex_count > 0u; k++) h = hash_bytes(h, &v[(uint64_t)k * (meshes[m].vertex_count - 1u) / 7u], sizeof(*v));
        g.rays.mesh_hash[m] = h;
    }
    g.rays.new_meshes = true;
    return 0;
}

int32_t pora_dx12_game_upload_ray_meshes(const uint32_t *meshes, size_t count) {
    if (!here()) return -99;
    if (count > PORA_MAX_MESH_SLOTS || (count > 0u && !meshes)) return -2;
    if (count > 0u) memcpy(g.ray_meshes, meshes, count * sizeof(uint32_t));
    g.ray_mesh_count = (uint32_t)count;
    return 0;
}

int32_t pora_dx12_game_upload_skin_weights(const SkinWeightGpu *weights, size_t count) {
    if (!here()) return -99;
    if (count == 0u || !weights) return -1;
    SkinWeightGpu *kept = realloc(g.weights, count * sizeof(*weights));
    if (!kept) return -3;
    g.weights = memcpy(kept, weights, count * sizeof(*weights));
    g.skin_count = (uint32_t)count;
    g.skin_changed = true;
    return 0;
}

int32_t pora_dx12_game_upload_bone_palettes(const BoneMatGpu *bones, size_t count) {
    if (!here()) return -99;
    if (count > MAX_BONES || (count > 0u && !bones)) return -1;
    if (count > 0u) memcpy(g.bones, bones, count * sizeof(*bones));
    g.bone_count = (uint32_t)count;
    return 0;
}

int32_t pora_dx12_game_set_flat_layer(const FlatQuad *quads, size_t quad_count, const uint32_t *art, size_t art_count) {
    if (!here()) return -99;
    if ((quad_count > 0u && !quads) || (art_count > 0u && !art)) return -1;
    size_t effects = 0u;
    // The shader reads the art without checks of its own
    for (size_t i = 0; i < quad_count; i++) {
        if ((quads[i].mirrored & 2u) != 0u) { // no art, see `flat_layer.slang`
            if (effects != i) return -4; // they must come first
            effects++;
        } else if ((uint64_t)quads[i].art_first + (uint64_t)quads[i].art_w * quads[i].art_h > art_count) return -2;
    }
    if (quad_count > g.quad_cap) {
        FlatQuad *grown = realloc(g.quads, quad_count * 2u * sizeof(*quads));
        if (!grown) return -3;
        g.quads = grown;
        g.quad_cap = quad_count * 2u;
    }
    if (quad_count > 0u) memcpy(g.quads, quads, quad_count * sizeof(*quads));
    g.quad_count = quad_count;
    g.effect_count = effects;
    if (art_count != g.art_count || !g.art.res) {
        static const uint32_t nothing[4] = {0};
        bool some = art_count > 0u;
        if (!begin() || !fill_buffer(&g.art, some ? art : nothing, some ? art_count * 4u : 16u, some ? art_count * 4u : 16u, STATE_READ) || !end()) return -8;
        g.art_count = art_count;
    }
    return 0;
}

int32_t pora_dx12_game_set_lamp_shadows(const LampDraw *draws, size_t draw_count, const DrawInstance *instances, size_t instance_count) {
    if (!here()) return -99;
    if ((draw_count > 0u && !draws) || (instance_count > 0u && !instances)) return -1;
    for (size_t i = 0; i < draw_count; i++)
        if (draws[i].tile >= LAMP_COLS * LAMP_ROWS || (uint64_t)draws[i].first + draws[i].count > instance_count) return -2;
    if (draw_count > g.lamp_draw_cap) {
        LampDraw *grown = realloc(g.lamp_draws, draw_count * 2u * sizeof(*draws));
        if (!grown) return -3;
        g.lamp_draws = grown;
        g.lamp_draw_cap = draw_count * 2u;
    }
    if (instance_count > g.lamp_inst_cap) {
        DrawInstance *grown = realloc(g.lamp_insts, instance_count * 2u * sizeof(*instances));
        if (!grown) return -3;
        g.lamp_insts = grown;
        g.lamp_inst_cap = instance_count * 2u;
    }
    if (draw_count > 0u) memcpy(g.lamp_draws, draws, draw_count * sizeof(*draws));
    if (instance_count > 0u) memcpy(g.lamp_insts, instances, instance_count * sizeof(*instances));
    g.lamp_draw_count = draw_count;
    g.lamp_inst_count = instance_count;
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// One picture

static void make_rtv(uint32_t i, ID3D12Resource *r) { ID3D12Device5_CreateRenderTargetView(g.dev, r, NULL, rtv(i)); }
static void make_dsv(uint32_t i, ID3D12Resource *r, bool samples) {
    D3D12_DEPTH_STENCIL_VIEW_DESC d = { .Format = DXGI_FORMAT_D32_FLOAT, .ViewDimension = samples ? D3D12_DSV_DIMENSION_TEXTURE2DMS : D3D12_DSV_DIMENSION_TEXTURE2D };
    ID3D12Device5_CreateDepthStencilView(g.dev, r, &d, dsv(i));
}

static bool make_targets(uint32_t w, uint32_t h) {
    Targets *t = &g.t;
    if (t->w == w && t->h == h) return true;
    Res *all[] = { &t->depth, &t->near_depth, &t->depth_ms, &t->color_ms, &t->fast_ms, &t->hdr, &t->open[0], &t->open[1], &t->out };
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) drop(all[i]);
    for (uint32_t i = 0; i < BLOOM_MIPS; i++) drop(&t->down[i]);
    for (uint32_t i = 0; i + 1u < BLOOM_MIPS; i++) drop(&t->bloom[i]);
    for (uint32_t i = 0; i < 5u; i++) { drop(&t->rays.raw[i]); drop(&t->rays.old[0][i]); drop(&t->rays.old[1][i]); }
    for (uint32_t i = 0; i < 4u; i++) { drop(&t->rays.smooth[0][i]); drop(&t->rays.smooth[1][i]); }
    Res back = { .res = t->readback };
    drop(&back);
    *t = (Targets){0};

    const D3D12_RESOURCE_FLAGS color = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, depth = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, writable = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    uint32_t hw = (w + 1u) / 2u, hh = (h + 1u) / 2u;
    if (!make_picture(&t->depth, w, h, DXGI_FORMAT_R32_TYPELESS, 1u, depth, D3D12_RESOURCE_STATE_DEPTH_WRITE)
        || !make_picture(&t->depth_ms, w, h, DXGI_FORMAT_R32_TYPELESS, 4u, depth, D3D12_RESOURCE_STATE_DEPTH_WRITE)
        || !make_picture(&t->near_depth, w, h, DXGI_FORMAT_R32_FLOAT, 1u, writable, STATE_WRITE)
        || !make_picture(&t->color_ms, w, h, HDR, 4u, color, D3D12_RESOURCE_STATE_RENDER_TARGET)
        || !make_picture(&t->fast_ms, w, h, SDR, 4u, color, D3D12_RESOURCE_STATE_RENDER_TARGET)
        || !make_picture(&t->hdr, w, h, HDR, 1u, color, D3D12_RESOURCE_STATE_RENDER_TARGET)
        || !make_picture(&t->out, w, h, SDR, 1u, color, D3D12_RESOURCE_STATE_RENDER_TARGET)
        || !make_picture(&t->open[0], hw, hh, HDR, 1u, writable, STATE_WRITE) || !make_picture(&t->open[1], hw, hh, HDR, 1u, writable, STATE_WRITE)) return false;
    for (uint32_t i = 0; i < BLOOM_MIPS; i++) {
        if (!make_picture(&t->down[i], hw, hh, HDR, 1u, writable, STATE_WRITE) || (i + 1u < BLOOM_MIPS && !make_picture(&t->bloom[i], hw, hh, HDR, 1u, writable, STATE_WRITE))) return false;
        hw = hw > 1u ? hw / 2u : 1u;
        hh = hh > 1u ? hh / 2u : 1u;
    }
    make_rtv(RTV_COLOR_MS, t->color_ms.res);
    make_rtv(RTV_FAST_MS, t->fast_ms.res);
    make_rtv(RTV_HDR, t->hdr.res);
    make_dsv(DSV_SCENE, t->depth.res, false);
    make_dsv(DSV_MS, t->depth_ms.res, true);
    t->pitch = (w * 4u + 255u) & ~255u;
    t->w = w;
    t->h = h;
    return true;
}

static bool is_skinned(const DrawInstance *i) { return i->metal_emit_flash[3] >= 4096.0f && (((uint32_t)llroundf(i->metal_emit_flash[3]) >> 12u) & 0xFFFu) != 0u; }
// `is_vsm_skip_mesh_id` in `pora_metal.m`
static bool casts_shadow(uint32_t mesh) { return mesh != 3u && mesh != 11u && mesh != 25u && mesh != 26u; }

// Everything about one picture that its passes share
typedef struct {
    D3D12_GPU_VIRTUAL_ADDRESS uniforms;
    Piece instances, lights, bones;
    const DrawInstance *sorted;
    uint32_t total, light_count, counts[PORA_MAX_MESH_SLOTS], offsets[PORA_MAX_MESH_SLOTS];
} Frame;

static void see_skin(Set s, const Frame *f) {
    read_buf(s, 11u, g.skin.res, 0u, g.skin.bytes / sizeof(SkinWeightGpu), sizeof(SkinWeightGpu));
    read_piece(s, 12u, f->bones, MAX_BONES, sizeof(BoneMatGpu));
}

#include "pora_dx12_trace.h"

static void draw_meshes(const Frame *f, uint32_t program, bool shadows) {
    ID3D12GraphicsCommandList4_SetPipelineState(g.cl, g.draw[program]);
    // The ground last, as on the Mac: most of it is hidden
    for (uint32_t ground = 0; ground < 2u; ground++)
        for (uint32_t m = 0; m < g.mesh_count; m++)
            if (f->counts[m] > 0u && (m <= 3u) == (ground == 1u) && (!shadows || casts_shadow(m))) draw_mesh(m, f->instances.va + (uint64_t)f->offsets[m] * sizeof(DrawInstance), f->counts[m]);
}

static void clear_depth(uint32_t i) { ID3D12GraphicsCommandList4_ClearDepthStencilView(g.cl, dsv(i), D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, NULL); }

// What the sun or moon sees, and with rich lighting below it what every lamp sees
static bool draw_shadows(const Frame *f, bool rich, Res *shadow) {
    if (!shadow->res) {
        if (!make_picture(shadow, SUN_PX, rich ? SUN_PX + LAMP_ROWS * LAMP_TILE_PX : SUN_PX, DXGI_FORMAT_R32_TYPELESS, 1u, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE)) return false;
    }
    make_dsv(DSV_SHADOW, shadow->res, false);
    to(shadow, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    clear_depth(DSV_SHADOW);
    Set s = new_set();
    see_skin(s, f);
    read_piece(s, 2u, f->lights, MAX_LIGHTS, sizeof(PointLightGpu));
    draw_begin(true, s, f->uniforms);
    D3D12_CPU_DESCRIPTOR_HANDLE d = dsv(DSV_SHADOW);
    draw_into(NULL, &d, 0u, 0u, SUN_PX, SUN_PX);
    draw_meshes(f, P_SHADOW, true);
    if (rich && g.lamp_draw_count > 0u) {
        Piece insts = piece(g.lamp_insts, g.lamp_inst_count * sizeof(DrawInstance), sizeof(DrawInstance));
        if (!insts.mem) return false;
        ID3D12GraphicsCommandList4_SetPipelineState(g.cl, g.draw[P_LAMP]);
        for (size_t i = 0; i < g.lamp_draw_count; i++) {
            LampDraw l = g.lamp_draws[i];
            if (l.mesh >= g.mesh_count) continue;
            if (i == 0u || g.lamp_draws[i - 1u].tile != l.tile) draw_into(NULL, &d, l.tile % LAMP_COLS * LAMP_TILE_PX, SUN_PX + l.tile / LAMP_COLS * LAMP_TILE_PX, LAMP_TILE_PX, LAMP_TILE_PX);
            draw_mesh(l.mesh, insts.va + (uint64_t)l.first * sizeof(DrawInstance), l.count);
        }
    }
    to(shadow, STATE_READ);
    return true;
}

// How open the surroundings of each point are and what light bounces there, then without its 4x4 pattern
static bool open_places(const Frame *f) {
    Targets *t = &g.t;
    if (!g.bounce.res && !make_buffer(&g.bounce, BOUNCE_TILES * 16u * 48u, true, D3D12_RESOURCE_STATE_COMMON)) return false;
    Set s = new_set();
    see_skin(s, f);
    draw_begin(true, s, f->uniforms);
    D3D12_CPU_DESCRIPTOR_HANDLE d = dsv(DSV_SCENE);
    to(&t->depth, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    clear_depth(DSV_SCENE);
    draw_into(NULL, &d, 0u, 0u, t->w, t->h);
    draw_meshes(f, P_DEPTH, false);
    to(&t->depth, STATE_READ);

    to(&g.bounce, STATE_WRITE);
    s = new_set();
    read_piece(s, 2u, f->lights, MAX_LIGHTS, sizeof(PointLightGpu));
    see_depth(s, 6u, &g.sun_lamps);
    write_buf(s, 7u, &g.bounce, 48u);
    run(C_BOUNCE, s, f->uniforms, 1u, BOUNCE_TILES, 1u);
    to(&g.bounce, STATE_READ);
    for (uint32_t k = 0; k < 2u; k++) {
        to(&t->open[k], STATE_WRITE);
        s = new_set();
        see_depth(s, 3u, &t->depth);
        if (k == 1u) see(s, 4u, &t->open[0]);
        read_buf(s, 8u, g.bounce.res, 0u, BOUNCE_TILES * 16u, 48u);
        write_to(s, 5u, &t->open[k]);
        run(k == 0u ? C_OPEN : C_OPEN_BLUR, s, f->uniforms, (t->open[k].w + 7u) / 8u, (t->open[k].h + 7u) / 8u, 1u);
        to(&t->open[k], STATE_READ);
    }
    return true;
}

static bool draw_flat(uint32_t program, uint32_t target, D3D12_GPU_VIRTUAL_ADDRESS uniforms, Res *depth, size_t first, size_t last) {
    if (first >= last) return true;
    Piece quads = piece(g.quads + first, (last - first) * sizeof(FlatQuad), sizeof(FlatQuad));
    if (!quads.mem) return false;
    Set s = new_set();
    read_piece(s, 1u, quads, last - first, sizeof(FlatQuad));
    read_buf(s, 2u, g.art.res, 0u, g.art.bytes / 4u, 4u);
    see_depth(s, 3u, depth);
    if (program == P_EFFECTS_TRACED) see_noise(s);
    draw_begin(false, s, uniforms);
    static const float still[4] = {0};
    ID3D12GraphicsCommandList4_SetGraphicsRoot32BitConstants(g.cl, ROOT_NUMBERS, 4u, still, 0u);
    D3D12_CPU_DESCRIPTOR_HANDLE c = rtv(target);
    draw_into(&c, NULL, 0u, 0u, g.t.w, g.t.h);
    ID3D12GraphicsCommandList4_SetPipelineState(g.cl, g.draw[program]);
    ID3D12GraphicsCommandList4_DrawInstanced(g.cl, 6u, (uint32_t)(last - first), 0u, 0u);
    return true;
}

static void average(Res *from, Res *into, DXGI_FORMAT format) {
    to(from, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
    to(into, D3D12_RESOURCE_STATE_RESOLVE_DEST);
    ID3D12GraphicsCommandList4_ResolveSubresource(g.cl, into->res, 0u, from->res, 0u, format);
    to(into, D3D12_RESOURCE_STATE_RENDER_TARGET);
}

// Light that shines over edges, then the tone of the whole picture
static void finish_rich(D3D12_GPU_VIRTUAL_ADDRESS uniforms, Res *depth, bool bloom) {
    Targets *t = &g.t;
    to(&t->hdr, STATE_READ);
    Set s;
    for (uint32_t i = 0; bloom && i < BLOOM_MIPS; i++) {
        to(&t->down[i], STATE_WRITE);
        s = new_set();
        see(s, 1u, i == 0u ? &t->hdr : &t->down[i - 1u]);
        see_depth(s, 2u, depth);
        write_to(s, 6u, &t->down[i]);
        run(C_BLOOM_DOWN, s, uniforms, (t->down[i].w + 7u) / 8u, (t->down[i].h + 7u) / 8u, 1u);
        to(&t->down[i], STATE_READ);
    }
    for (uint32_t i = BLOOM_MIPS - 1u; bloom && i-- > 0u;) {
        to(&t->bloom[i], STATE_WRITE);
        s = new_set();
        see(s, 1u, &t->down[i]);
        see(s, 3u, i == BLOOM_MIPS - 2u ? &t->down[i + 1u] : &t->bloom[i + 1u]);
        write_to(s, 6u, &t->bloom[i]);
        run(C_BLOOM_UP, s, uniforms, (t->bloom[i].w + 7u) / 8u, (t->bloom[i].h + 7u) / 8u, 1u);
        to(&t->bloom[i], STATE_READ);
    }
    s = new_set();
    see(s, 1u, &t->hdr);
    see_depth(s, 2u, depth);
    if (bloom) see(s, 3u, &t->bloom[0]);
    draw_begin(false, s, uniforms);
    D3D12_CPU_DESCRIPTOR_HANDLE c = rtv(RTV_OUT);
    draw_into(&c, NULL, 0u, 0u, t->w, t->h);
    ID3D12GraphicsCommandList4_SetPipelineState(g.cl, g.draw[P_POST]);
    ID3D12GraphicsCommandList4_DrawInstanced(g.cl, 3u, 1u, 0u, 0u);
}

// Records and sends the work for one picture into `out`, which ends in the state `after`
static bool draw_picture(const FrameUniforms *uniforms, const DrawInstance *instances, size_t instance_count, const PointLightGpu *lights, size_t light_count,
                         uint32_t w, uint32_t h, Res *out, D3D12_RESOURCE_STATES after) {
    pora_gpu_error_clear();
    if (!g.mesh_count) { pora_gpu_error_set("no meshes were sent"); return false; }
    if (!begin() || !make_targets(w, h)) return false;
    if (!out) out = &g.t.out;
    const uint32_t which = (uint32_t)(g.slot - g.slots);
    ID3D12GraphicsCommandList4_EndQuery(g.cl, g.times, D3D12_QUERY_TYPE_TIMESTAMP, which * 2u);
    if (g.skin_changed) {
        static const SkinWeightGpu nobody = {0};
        uint32_t whole = g.vertex_count > g.skin_count ? g.vertex_count : g.skin_count;
        if (!fill_buffer(&g.skin, g.weights ? g.weights : &nobody, (g.weights ? g.skin_count : 1u) * sizeof(SkinWeightGpu), (uint64_t)whole * sizeof(SkinWeightGpu), STATE_READ)) return false;
        g.skin_changed = false;
    }

    // Instances of one mesh lie together
    Frame f = { .total = instance_count > MAX_INSTANCES ? MAX_INSTANCES : (uint32_t)instance_count, .light_count = light_count > MAX_LIGHTS ? MAX_LIGHTS : (uint32_t)light_count };
    #define MESH_OF(i) ((lroundf((i).scale_mesh[3]) < 0 || (uint32_t)lroundf((i).scale_mesh[3]) >= g.mesh_count) ? 0u : (uint32_t)lroundf((i).scale_mesh[3]))
    for (uint32_t i = 0; i < f.total; i++) f.counts[MESH_OF(instances[i])]++;
    uint32_t next[PORA_MAX_MESH_SLOTS], sum = 0u;
    for (uint32_t m = 0; m < g.mesh_count; m++) { next[m] = f.offsets[m] = sum; sum += f.counts[m]; }
    DrawInstance *sorted = calloc(f.total + 1u, sizeof(*sorted));
    if (!sorted) return false;
    for (uint32_t i = 0; i < f.total; i++) sorted[next[MESH_OF(instances[i])]++] = instances[i];
    #undef MESH_OF
    f.sorted = sorted;
    f.instances = piece(sorted, (f.total + 1u) * sizeof(*sorted), sizeof(*sorted));
    f.lights = piece(NULL, MAX_LIGHTS * sizeof(PointLightGpu), sizeof(PointLightGpu));
    f.bones = piece(g.bones, sizeof(g.bones), sizeof(BoneMatGpu));

    FrameUniforms u = *uniforms;
    // Bits of `reserved0[2]`: 1 and 2 rays (3: none), 8 new game, 16 rich lighting
    uint32_t mode = u.reserved0[2] >= 0.0f ? (uint32_t)floorf(u.reserved0[2]) : 0u;
    const bool rich = (mode & 16u) != 0u, traced = rich && (mode & 3u) != 3u;
    bool sent = false;
    if (traced && !g.rays.able) { pora_gpu_error_set("%s has no ray tracing hardware", g.name); goto done; }
    if (!f.instances.mem || !f.lights.mem || !f.bones.mem) goto done;
    memset(f.lights.mem, 0, MAX_LIGHTS * sizeof(PointLightGpu));
    if (f.light_count > 0u) memcpy(f.lights.mem, lights, f.light_count * sizeof(PointLightGpu));
    if (fabsf(u.prev_vp_col0[0]) + fabsf(u.prev_vp_col1[1]) + fabsf(u.prev_vp_col2[2]) + fabsf(u.prev_vp_col3[3]) < 1e-6f) {
        u.prev_vp_col0 = u.vp_col0;
        u.prev_vp_col1 = u.vp_col1;
        u.prev_vp_col2 = u.vp_col2;
        u.prev_vp_col3 = u.vp_col3;
    }
    u.svt_params[3] = (float)(FLAGS_ALWAYS | (rich ? FLAGS_RICH : 0u) | (traced ? 4096u : 0u));
    u.viewport_counts[0] = (float)w;
    u.viewport_counts[1] = (float)h;
    u.reserved0[3] = (float)(((uint32_t)fmaxf(u.reserved0[3], 0.0f) & 0xFFFF00u) | (g.mesh_count & 0xFFu));
    f.uniforms = piece(&u, sizeof(u), 256u).va;
    if (!f.uniforms) goto done;

    D3D12_VERTEX_BUFFER_VIEW vb = { ID3D12Resource_GetGPUVirtualAddress(g.vbuf.res), g.vertex_count * (uint32_t)sizeof(VertexGpu), sizeof(VertexGpu) };
    D3D12_INDEX_BUFFER_VIEW ib = { ID3D12Resource_GetGPUVirtualAddress(g.ibuf.res), g.index_count * 4u, DXGI_FORMAT_R32_UINT };
    #define BIND_MESHES() (ID3D12GraphicsCommandList4_IASetVertexBuffers(g.cl, 0u, 1u, &vb), ID3D12GraphicsCommandList4_IASetIndexBuffer(g.cl, &ib))
    Targets *t = &g.t;
    Res *shadow = rich ? &g.sun_lamps : &g.sun_only;
    if (!traced) t->rays.ready = false;
    if (traced && !trace_light(&f, &u)) goto done;
    BIND_MESHES();
    if (!traced && !draw_shadows(&f, rich, shadow)) goto done;
    if (rich && !traced && !open_places(&f)) goto done;

    // The picture, with four samples in each pixel
    Res *many = rich ? &t->color_ms : &t->fast_ms;
    to(many, D3D12_RESOURCE_STATE_RENDER_TARGET);
    to(&t->depth_ms, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    to(out, D3D12_RESOURCE_STATE_RENDER_TARGET);
    make_rtv(RTV_OUT, out->res);
    D3D12_CPU_DESCRIPTOR_HANDLE c = rtv(rich ? RTV_COLOR_MS : RTV_FAST_MS), d = dsv(DSV_MS);
    static const float bare_rich[4] = { 0.02f, 0.03f, 0.06f, 0.0f }, bare_fast[4] = {0};
    ID3D12GraphicsCommandList4_ClearRenderTargetView(g.cl, c, rich ? bare_rich : bare_fast, 0u, NULL);
    clear_depth(DSV_MS);
    Set s = new_set();
    read_piece(s, 2u, f.lights, MAX_LIGHTS, sizeof(PointLightGpu));
    see_skin(s, &f);
    if (traced) see_traced(s);
    else {
        see_depth(s, 3u, shadow);
        if (rich) see(s, 5u, &t->open[1]);
    }
    draw_begin(true, s, f.uniforms);
    draw_into(&c, &d, 0u, 0u, w, h);
    draw_meshes(&f, traced ? P_MESH_TRACED : rich ? P_MESH_RICH : P_MESH_FAST, false);
    // The sky last: most of it is hidden
    ID3D12GraphicsCommandList4_SetPipelineState(g.cl, g.draw[rich ? P_SKY_RICH : P_SKY_FAST]);
    ID3D12GraphicsCommandList4_SetGraphicsRootShaderResourceView(g.cl, ROOT_INSTANCES, f.instances.va);
    ID3D12GraphicsCommandList4_DrawInstanced(g.cl, 3u, 1u, 0u, 0u);

    Res *depth = &t->depth;
    if (!rich || traced) {
        depth = &t->near_depth;
        to(&t->depth_ms, STATE_READ);
        to(depth, STATE_WRITE);
        s = new_set();
        D3D12_SHADER_RESOURCE_VIEW_DESC ms = { .Format = DXGI_FORMAT_R32_FLOAT, .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS, .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
        ID3D12Device5_CreateShaderResourceView(g.dev, t->depth_ms.res, &ms, view(s, 0u));
        dx12_uav_tex2d((ID3D12Device *)g.dev, depth->res, DXGI_FORMAT_R32_FLOAT, view(s, VIEWS));
        run(C_FIRST_SAMPLE, s, f.uniforms, (w + 7u) / 8u, (h + 7u) / 8u, 1u);
        to(depth, STATE_READ);
    }
    if (rich) {
        average(many, &t->hdr, HDR);
        if (!draw_flat(traced ? P_EFFECTS_TRACED : P_EFFECTS, RTV_HDR, f.uniforms, depth, 0u, g.effect_count)) goto done;
        finish_rich(f.uniforms, depth, u.ground_color_mode[3] <= 0.5f);
    } else average(many, out, SDR);
    if (!draw_flat(P_FLAT, RTV_OUT, f.uniforms, depth, rich ? g.effect_count : 0u, g.quad_count)) goto done;

    if (after == D3D12_RESOURCE_STATE_COPY_SOURCE) {
        if (!t->readback) t->readback = dx12_create_buffer((ID3D12Device *)g.dev, D3D12_HEAP_TYPE_READBACK, (uint64_t)t->pitch * h, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!t->readback) { pora_gpu_error_set("no memory for the picture"); goto done; }
        to(out, after);
        D3D12_TEXTURE_COPY_LOCATION into = { .pResource = t->readback, .Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }, from = { .pResource = out->res, .Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
        into.PlacedFootprint.Footprint = (D3D12_SUBRESOURCE_FOOTPRINT){ SDR, w, h, 1u, t->pitch };
        ID3D12GraphicsCommandList4_CopyTextureRegion(g.cl, &into, 0u, 0u, 0u, &from, NULL);
    }
    to(out, after);
    ID3D12GraphicsCommandList4_EndQuery(g.cl, g.times, D3D12_QUERY_TYPE_TIMESTAMP, which * 2u + 1u);
    ID3D12GraphicsCommandList4_ResolveQueryData(g.cl, g.times, D3D12_QUERY_TYPE_TIMESTAMP, which * 2u, 2u, g.times_back, which * 16u);
    sent = end() && g_pora_gpu_error[0] == '\0';
done:
    free(sorted);
    if (!sent) {
        ID3D12GraphicsCommandList4_Close(g.cl);
        pora_gpu_error_set("a picture failed");
    }
    return sent;
}

// How long the GPU took for the picture in slot `which`, which has to be finished
static uint64_t time_of(uint32_t which) {
    UINT64 rate = 0u, *at = NULL, took = 0u;
    if (FAILED(ID3D12CommandQueue_GetTimestampFrequency(g.queue, &rate)) || rate == 0u) return 0u;
    D3D12_RANGE part_of = { which * 16u, which * 16u + 16u };
    if (FAILED(ID3D12Resource_Map(g.times_back, 0u, &part_of, (void **)&at))) return 0u;
    if (at[which * 2u + 1u] > at[which * 2u]) took = (at[which * 2u + 1u] - at[which * 2u]) * 1000000u / rate;
    ID3D12Resource_Unmap(g.times_back, 0u, &(D3D12_RANGE){0});
    return took;
}

int32_t pora_dx12_game_render_png(const FrameUniforms *uniforms, const DrawInstance *instances, size_t instance_count, const PointLightGpu *lights, size_t light_count,
                                  uint32_t w, uint32_t h, const char *path, uint64_t *stats) {
    if (!here()) return -99;
    if (!uniforms || !path || w == 0u || h == 0u) return -1;
    if (!draw_picture(uniforms, instances, instance_count, lights, light_count, w, h, NULL, D3D12_RESOURCE_STATE_COPY_SOURCE) || !wait_idle()) return -8;
    if (stats) stats[0] = time_of((uint32_t)(g.slot - g.slots));
    uint8_t *pixels = malloc((size_t)w * h * 4u), *mem = NULL;
    int32_t rc = -3;
    if (pixels && SUCCEEDED(ID3D12Resource_Map(g.t.readback, 0u, NULL, (void **)&mem))) {
        for (uint32_t y = 0; y < h; y++) memcpy(pixels + (size_t)y * w * 4u, mem + (size_t)y * g.t.pitch, (size_t)w * 4u);
        ID3D12Resource_Unmap(g.t.readback, 0u, &(D3D12_RANGE){0});
        rc = pora_write_rgba_png(pixels, w, h, path);
    }
    if (rc != 0) pora_gpu_error_set("cannot write image: %s", path);
    free(pixels);
    return rc;
}

int32_t pora_dx12_game_can_trace(void) { return !here() || !g.rays.able ? 0 : g.software ? 2 : 1; }

uint64_t pora_dx12_game_device_name(uint8_t *dst, size_t len) {
    const char *name = here() ? g.name : "no graphics card";
    size_t n = strlen(name) < len ? strlen(name) : len;
    memcpy(dst, name, n);
    return n;
}

uint64_t pora_dx12_game_last_error(uint8_t *dst, size_t len) { return pora_gpu_error_copy(dst, len); }

#include "pora_dx12_window.h"
#endif
