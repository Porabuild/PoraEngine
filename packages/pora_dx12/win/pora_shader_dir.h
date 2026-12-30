// Shader directory lookup + "why did the GPU context fail" text shared by the Metal, Vulkan and DX12 shims.
// The copies in packages/pora_metal/mac, packages/pora_vulkan/linux and packages/pora_dx12/win are byte-identical.
#ifndef PORA_SHADER_DIR_H
#define PORA_SHADER_DIR_H

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#define PORA_SHADER_PATH_CAP 1024

static char g_pora_gpu_error[2048];

static inline void pora_gpu_error_clear(void) { g_pora_gpu_error[0] = '\0'; }

// Keeps the FIRST failure: it is the root cause, later ones are consequences.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 1, 2)))
#endif
static inline void pora_gpu_error_set(const char *fmt, ...) {
    if (g_pora_gpu_error[0] != '\0') return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_pora_gpu_error, sizeof(g_pora_gpu_error), fmt, ap);
    va_end(ap);
}

static inline uint64_t pora_gpu_error_copy(uint8_t *dst, size_t dst_len) {
    size_t len = strlen(g_pora_gpu_error);
    if (len > dst_len) len = dst_len;
    if (dst && len > 0u) memcpy(dst, g_pora_gpu_error, len);
    return (uint64_t)len;
}

static inline int pora_is_dir(const char *path) {
#if defined(_WIN32)
    DWORD attrs = GetFileAttributesA(path);
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u;
#else
    struct stat st;
    return stat(path, &st) == 0 && (st.st_mode & S_IFMT) == S_IFDIR;
#endif
}

// Directory holding the running executable (symlinks resolved), without a trailing separator.
static inline int pora_executable_dir(char *dst, size_t cap) {
    char exe[PORA_SHADER_PATH_CAP];
#if defined(__APPLE__)
    char raw[PORA_SHADER_PATH_CAP];
    uint32_t raw_cap = (uint32_t)sizeof(raw);
    if (_NSGetExecutablePath(raw, &raw_cap) != 0) return 0;
    char *real = realpath(raw, NULL);
    if (!real) return 0;
    int n = snprintf(exe, sizeof(exe), "%s", real);
    free(real);
    if (n <= 0 || (size_t)n >= sizeof(exe)) return 0;
#elif defined(_WIN32)
    DWORD n = GetModuleFileNameA(NULL, exe, (DWORD)sizeof(exe));
    if (n == 0u || n >= (DWORD)sizeof(exe)) return 0;
#else
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1u);
    if (n <= 0 || (size_t)n >= sizeof(exe) - 1u) return 0;
    exe[n] = '\0';
#endif
    char *slash = strrchr(exe, '/');
#if defined(_WIN32)
    char *bslash = strrchr(exe, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
    if (!slash) return 0;
    *slash = '\0';
    int w = snprintf(dst, cap, "%s", exe);
    return w > 0 && (size_t)w < cap;
}

// Resolution order: `PORA_SHADER_DIR` (used as given, never second-guessed), the caller's directory,
// `out/shaders` in the working directory or up to two parents, then the same places next to the executable.
// Returns 0 and records an error listing what was searched when no directory exists.
static inline int pora_resolve_shader_dir(const char *requested, char *dst, size_t cap) {
    const char *env = getenv("PORA_SHADER_DIR");
    if (env && env[0] != '\0') {
        if (!pora_is_dir(env)) {
            pora_gpu_error_set("shader directory not found: %s (from PORA_SHADER_DIR)", env);
            return 0;
        }
        int w = snprintf(dst, cap, "%s", env);
        return w > 0 && (size_t)w < cap;
    }
    const char *cwd_dirs[4] = { requested, "out/shaders", "../out/shaders", "../../out/shaders" };
    for (int i = 0; i < 4; i++) {
        if (cwd_dirs[i] && cwd_dirs[i][0] != '\0' && pora_is_dir(cwd_dirs[i])) {
            int w = snprintf(dst, cap, "%s", cwd_dirs[i]);
            return w > 0 && (size_t)w < cap;
        }
    }
    char exe_dir[PORA_SHADER_PATH_CAP];
    if (pora_executable_dir(exe_dir, sizeof(exe_dir))) {
        static const char *const kRel[4] = { "shaders", "out/shaders", "../out/shaders", "../../out/shaders" };
        for (int i = 0; i < 4; i++) {
            int w = snprintf(dst, cap, "%s/%s", exe_dir, kRel[i]);
            if (w > 0 && (size_t)w < cap && pora_is_dir(dst)) return 1;
        }
    } else {
        snprintf(exe_dir, sizeof(exe_dir), "(unknown executable directory)");
    }
    pora_gpu_error_set(
        "shader directory not found: out/shaders (searched the working directory, its two parents, and %s); "
        "build the shaders or set PORA_SHADER_DIR", exe_dir);
    if (cap > 0u) dst[0] = '\0';
    return 0;
}

#endif
