// Pora Engine — State-Preserving Live Hot-Reload Host Shim (`packages/pora_hot/c/pora_hot_host.c`)
// Loads generation-stamped Blood `--emit dylib --state-type` images via dlopen/LoadLibraryA
// while preserving the host's `std.hot.box_new<ArenaGame>` live state across generations.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <dlfcn.h>
#  include <unistd.h>
#endif

typedef uint64_t (*PoraHotStepFn)(
    uint64_t state_box,
    float dt,
    float move_x,
    float move_z,
    uint32_t dash,
    float aim_yaw,
    float aim_dist,
    uint32_t buttons,
    uint32_t rpg_cmd_op,
    uint32_t rpg_cmd_arg
);

typedef struct {
#if defined(_WIN32)
    HMODULE lib;
#else
    void *lib;
#endif
    PoraHotStepFn step_fn;
    uint32_t generation;
    char copy_path[512];
} PoraHotHandle;

static char g_last_err[512] = {0};

static void set_err(const char *msg) {
    if (!msg) msg = "unknown hot-reload error";
    snprintf(g_last_err, sizeof(g_last_err), "%s", msg);
}

static int copy_file_bytes(const char *src, const char *dst) {
    FILE *in = fopen(src, "rb");
    if (!in) return -1;
    FILE *out = fopen(dst, "wb");
    if (!out) {
        fclose(in);
        return -2;
    }
    uint8_t buf[16384];
    size_t n = 0;
    while ((n = fread(buf, 1, sizeof(buf), in)) > 0) {
        if (fwrite(buf, 1, n, out) != n) {
            fclose(in);
            fclose(out);
            return -3;
        }
    }
    fclose(in);
    fclose(out);
    return 0;
}

uint64_t pora_hot_host_load(const char *dylib_path, const char *symbol_name, uint32_t generation) {
    g_last_err[0] = '\0';
    if (!dylib_path || !symbol_name) {
        set_err("null dylib_path or symbol_name");
        return 0;
    }

    PoraHotHandle *h = (PoraHotHandle *)calloc(1, sizeof(PoraHotHandle));
    if (!h) {
        set_err("out of memory");
        return 0;
    }
    h->generation = generation;

    // Copy to a generation-unique sibling path so macOS dyld / Linux ld.so never returns a cached image.
#if defined(_WIN32)
    snprintf(h->copy_path, sizeof(h->copy_path), "%s.gen%u.dll", dylib_path, generation);
#elif defined(__APPLE__)
    snprintf(h->copy_path, sizeof(h->copy_path), "%s.gen%u.dylib", dylib_path, generation);
#else
    snprintf(h->copy_path, sizeof(h->copy_path), "%s.gen%u.so", dylib_path, generation);
#endif

    if (copy_file_bytes(dylib_path, h->copy_path) != 0) {
        set_err("failed to stage generation-stamped dylib copy");
        free(h);
        return 0;
    }

#if defined(_WIN32)
    h->lib = LoadLibraryA(h->copy_path);
    if (!h->lib) {
        set_err("LoadLibraryA failed");
        DeleteFileA(h->copy_path);
        free(h);
        return 0;
    }
    h->step_fn = (PoraHotStepFn)(void *)GetProcAddress(h->lib, symbol_name);
    if (!h->step_fn) {
        set_err("GetProcAddress failed");
        FreeLibrary(h->lib);
        DeleteFileA(h->copy_path);
        free(h);
        return 0;
    }
#else
    h->lib = dlopen(h->copy_path, RTLD_NOW | RTLD_LOCAL);
    if (!h->lib) {
        set_err(dlerror());
        unlink(h->copy_path);
        free(h);
        return 0;
    }
    void *sym = dlsym(h->lib, symbol_name);
    if (!sym) {
        set_err(dlerror());
        dlclose(h->lib);
        unlink(h->copy_path);
        free(h);
        return 0;
    }
    memcpy(&h->step_fn, &sym, sizeof(h->step_fn));
#endif

    return (uint64_t)(uintptr_t)h;
}

uint64_t pora_hot_host_step(
    uint64_t handle,
    uint64_t state_box,
    float dt,
    float move_x,
    float move_z,
    uint32_t dash,
    float aim_yaw,
    float aim_dist,
    uint32_t buttons,
    uint32_t rpg_cmd_op,
    uint32_t rpg_cmd_arg
) {
    if (handle == 0 || state_box == 0) return 0;
    PoraHotHandle *h = (PoraHotHandle *)(uintptr_t)handle;
    if (!h->step_fn) return 0;
    return h->step_fn(
        state_box, dt, move_x, move_z, dash, aim_yaw, aim_dist, buttons, rpg_cmd_op, rpg_cmd_arg
    );
}

void pora_hot_host_unload(uint64_t handle) {
    if (handle == 0) return;
    PoraHotHandle *h = (PoraHotHandle *)(uintptr_t)handle;
#if defined(_WIN32)
    if (h->lib) FreeLibrary(h->lib);
    if (h->copy_path[0]) DeleteFileA(h->copy_path);
#else
    if (h->lib) dlclose(h->lib);
    if (h->copy_path[0]) unlink(h->copy_path);
#endif
    free(h);
}

uint64_t pora_hot_host_last_error(uint8_t *dst, size_t dst_len) {
    size_t len = strlen(g_last_err);
    if (len > dst_len) len = dst_len;
    if (dst && len > 0) memcpy(dst, g_last_err, len);
    return (uint64_t)len;
}
