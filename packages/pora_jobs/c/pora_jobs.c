// Pora Engine — Lock-Free Multi-Threaded Chase-Lev Work-Stealing Job System (`pora_jobs`).
// 100% MIT C23, zero external dependencies, cross-OS (`pthread` on macOS/Linux, Win32 threads
// on Windows). Compiles cleanly under `clang -std=c23 -Wall -Wextra -Werror -fsyntax-only`
// on macOS, `-D__linux__`, and `-D_WIN32`.
//
// Wave 9 Production Engine Workloads:
//   - `pora_jobs_parallel_eval_actor_poses_and_ik`: 16-joint Motion-Matched Hero + 12-joint × 4
//     organic Enemy DualQuat FK + rolling-terrain 2-bone foot-locking IK + aim-yaw twist +
//     BoneMatGpu (48B) packing across live combat actors, 100% BIT-IDENTICAL to Pure-Blood
//     `pora_anim.eval_w9_actor_poses_batch_serial`!
//   - `pora_jobs_parallel_extract_instances_and_sdf`: 2-phase lock-free parallel chunk prefix-sum
//     frustum/distance culling & DrawInstance + NanitePrevInstanceGpu + SdfOccluderGpu extraction,
//     100% BIT-IDENTICAL to Pure-Blood `pora_scene.extract_cull_batch_serial`!
//   - `pora_jobs_parallel_step_destruction_and_foliage`: Unified work-stealing parallel step over
//     fractured masonry debris + wind-animated foliage blades, 100% BIT-IDENTICAL to Pure-Blood
//     `pora_physics.step_destruction_and_foliage_serial`!
//   - Persistent ref-counted session `JobRuntime` pool (`pora_jobs_runtime_acquire/release/metrics`)
//     with zero per-frame thread creation, zero steady-state heap allocations, and zero orphan threads.

#pragma STDC FP_CONTRACT OFF

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PORA_JOBS_MAX_THREADS        16u
#define PORA_JOBS_DEFAULT_CAP         4u
#define PORA_JOBS_DEQUE_CAP        2048u
#define PORA_JOBS_DEQUE_MASK       (PORA_JOBS_DEQUE_CAP - 1u)
#define PORA_JOBS_SPIN_ITERS       2048u
#define PORA_JOBS_COMPACT_MAX_CHUNKS 2048u

#if defined(_WIN32)
#  if defined(__has_include) && __has_include(<windows.h>)
#    ifndef WIN32_LEAN_AND_MEAN
#      define WIN32_LEAN_AND_MEAN
#    endif
#    include <malloc.h>
#    include <windows.h>
#  else
#    define WINAPI
     typedef void *HANDLE;
     typedef int BOOL;
     typedef uint32_t DWORD;
     typedef int64_t LONGLONG;
     typedef struct { uint32_t LowPart; int32_t HighPart; } LARGE_INTEGER_PARTS;
     typedef union { LARGE_INTEGER_PARTS u; LONGLONG QuadPart; } LARGE_INTEGER;
     typedef struct { void *Ptr; } SRWLOCK;
     typedef struct { void *Ptr; } CONDITION_VARIABLE;
     typedef struct {
         uint32_t dwOemId;
         uint32_t dwPageSize;
         void *lpMinimumApplicationAddress;
         void *lpMaximumApplicationAddress;
         uintptr_t dwActiveProcessorMask;
         DWORD dwNumberOfProcessors;
         DWORD dwProcessorType;
         DWORD dwAllocationGranularity;
         uint16_t wProcessorLevel;
         uint16_t wProcessorRevision;
     } SYSTEM_INFO;
     typedef DWORD (WINAPI *LPTHREAD_START_ROUTINE)(void *);
#    define INFINITE 0xFFFFFFFFu
#    define SRWLOCK_INIT { NULL }
     HANDLE CreateThread(void *, size_t, LPTHREAD_START_ROUTINE, void *, DWORD, DWORD *);
     DWORD WaitForSingleObject(HANDLE, DWORD);
     BOOL CloseHandle(HANDLE);
     void GetSystemInfo(SYSTEM_INFO *);
     void InitializeSRWLock(SRWLOCK *);
     void AcquireSRWLockExclusive(SRWLOCK *);
     void ReleaseSRWLockExclusive(SRWLOCK *);
     void InitializeConditionVariable(CONDITION_VARIABLE *);
     BOOL SleepConditionVariableSRW(CONDITION_VARIABLE *, SRWLOCK *, DWORD, uint32_t);
     void WakeAllConditionVariable(CONDITION_VARIABLE *);
     BOOL QueryPerformanceCounter(LARGE_INTEGER *);
     BOOL QueryPerformanceFrequency(LARGE_INTEGER *);
     BOOL SwitchToThread(void);
     void *_aligned_malloc(size_t, size_t);
     void _aligned_free(void *);
#  endif
   typedef HANDLE pora_thread_t;
   typedef SRWLOCK pora_mutex_t;
   typedef CONDITION_VARIABLE pora_cond_t;
#  define PORA_MUTEX_STATIC_INIT SRWLOCK_INIT
#else
#  include <pthread.h>
#  include <sched.h>
#  include <time.h>
#  include <unistd.h>
   typedef pthread_t pora_thread_t;
   typedef pthread_mutex_t pora_mutex_t;
   typedef pthread_cond_t pora_cond_t;
#  define PORA_MUTEX_STATIC_INIT PTHREAD_MUTEX_INITIALIZER
#endif

static inline void pora_cpu_pause(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

static inline void pora_thread_yield(void) {
#if defined(_WIN32)
    (void)SwitchToThread();
#else
    (void)sched_yield();
#endif
}

static uint64_t pora_jobs_now_us(void) {
#if defined(_WIN32)
    static LARGE_INTEGER s_freq = {0};
    if (s_freq.QuadPart == 0) (void)QueryPerformanceFrequency(&s_freq);
    LARGE_INTEGER now = {0};
    (void)QueryPerformanceCounter(&now);
    if (s_freq.QuadPart <= 0) return 0u;
    return (uint64_t)((now.QuadPart * 1000000LL) / s_freq.QuadPart);
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)(ts.tv_nsec / 1000L);
    }
    return 0u;
#endif
}

static void pora_mutex_init(pora_mutex_t *m) {
#if defined(_WIN32)
    InitializeSRWLock(m);
#else
    (void)pthread_mutex_init(m, NULL);
#endif
}

static void pora_mutex_destroy(pora_mutex_t *m) {
#if defined(_WIN32)
    (void)m;
#else
    (void)pthread_mutex_destroy(m);
#endif
}

static void pora_sync_init(pora_mutex_t *m, pora_cond_t *c) {
#if defined(_WIN32)
    InitializeSRWLock(m);
    InitializeConditionVariable(c);
#else
    (void)pthread_mutex_init(m, NULL);
    (void)pthread_cond_init(c, NULL);
#endif
}

static void pora_sync_destroy(pora_mutex_t *m, pora_cond_t *c) {
#if defined(_WIN32)
    (void)m;
    (void)c;
#else
    (void)pthread_cond_destroy(c);
    (void)pthread_mutex_destroy(m);
#endif
}

static void pora_sync_lock(pora_mutex_t *m) {
#if defined(_WIN32)
    AcquireSRWLockExclusive(m);
#else
    (void)pthread_mutex_lock(m);
#endif
}

static void pora_sync_unlock(pora_mutex_t *m) {
#if defined(_WIN32)
    ReleaseSRWLockExclusive(m);
#else
    (void)pthread_mutex_unlock(m);
#endif
}

static void pora_sync_wait(pora_cond_t *c, pora_mutex_t *m) {
#if defined(_WIN32)
    (void)SleepConditionVariableSRW(c, m, INFINITE, 0u);
#else
    (void)pthread_cond_wait(c, m);
#endif
}

static void pora_sync_broadcast(pora_cond_t *c) {
#if defined(_WIN32)
    WakeAllConditionVariable(c);
#else
    (void)pthread_cond_broadcast(c);
#endif
}

// ============================================================================
// Public ABI PODs (verified with static_assert against Blood `@repr(C)` layouts)
// ============================================================================

typedef void (*PoraJobRangeFn)(uint32_t start, uint32_t end, uint32_t worker_id, void *ctx);

typedef struct {
    float px;
    float py;
    float pz;
    float yaw;
    float target_x;
    float target_y;
    float target_z;
    float anim_phase;
    float scale;
    float bound_radius;
    float lod_bias;
    uint32_t entity_id;
} PoraJobEntityIn; // 48 bytes

typedef struct {
    float world_x;
    float world_y;
    float world_z;
    float yaw_out;
    float ik_elbow_x;
    float ik_elbow_y;
    float ik_elbow_z;
    float ik_wrist_x;
    float ik_wrist_y;
    float ik_wrist_z;
    float hip_rot_w;
    float dist_sq;
    uint32_t lod_ring;
    uint32_t culled;
    uint32_t reserved;
    uint32_t elem_hash;
} PoraJobInstanceOut; // 64 bytes

typedef struct {
    float cam_x;
    float cam_y;
    float cam_z;
    float time_s;
    float fwd_x;
    float fwd_y;
    float fwd_z;
    float cos_half_fov;
    float max_dist;
    uint32_t ik_iterations;
    uint32_t pad0;
    uint32_t pad1;
} PoraJobFrameParams; // 48 bytes

typedef struct {
    uint32_t items_processed;
    uint32_t chunks_total;
    uint32_t chunks_stolen;
    uint32_t active_workers;
    uint64_t elapsed_us;
    uint64_t output_fnv64;
} PoraJobDispatchStats; // 32 bytes

typedef struct {
    uint32_t mt_worker_threads;
    uint32_t hw_cores;
    uint32_t active_workers_last;
    uint32_t pad0;
    uint64_t jobs_executed;
    uint64_t dispatches_total;
    uint64_t steals;
    uint64_t parallel_eval_us;
} PoraJobRuntimeMetrics; // 48 bytes

// Matches `pora_anim.W9ActorAnimInput` (64B)
typedef struct {
    float world_x;
    float world_y;
    float world_z;
    float world_yaw;
    float aim_yaw;
    float speed_mps;
    float stride_phase;
    float action_time;
    float blend_alpha;
    float recoil_impulse;
    uint32_t archetype;
    uint32_t action_tag;
    uint32_t weapon_kind;
    uint32_t biome_id;
    uint32_t bone_offset;
    uint32_t flags;
} PoraW9ActorAnimInput; // 64 bytes

// Matches `pora_rhi.BoneMatGpu` (48B, align 16)
typedef struct {
    _Alignas(16) float row0[4];
    float row1[4];
    float row2[4];
} PoraBoneMatGpu; // 48 bytes

// Matches `pora_scene.ActorCullInput` (64B)
typedef struct {
    float pos_x;
    float pos_y;
    float pos_z;
    float yaw;
    float prev_x;
    float prev_y;
    float prev_z;
    float prev_yaw;
    float scale_x;
    float scale_y;
    float scale_z;
    float bound_radius;
    uint32_t albedo_rough_rgba8;
    uint32_t pbr_flash_mesh_u32;
    uint32_t tag12_bone12_sdf8;
    uint32_t flags;
} PoraActorCullInput; // 64 bytes

// Matches `pora_scene.SceneCullParams` (48B)
typedef struct {
    float cam_x;
    float cam_y;
    float cam_z;
    float max_dist;
    float fwd_x;
    float fwd_y;
    float fwd_z;
    float cos_half_fov;
    float sdf_max_dist;
    uint32_t max_instances;
    uint32_t max_sdf_occluders;
    uint32_t flags;
} PoraSceneCullParams; // 48 bytes

// Matches `pora_scene.SceneExtractSummary` (16B)
typedef struct {
    uint32_t visible_instances;
    uint32_t culled_instances;
    uint32_t sdf_emitted;
    uint32_t total_evaluated;
} PoraSceneExtractSummary; // 16 bytes

// Matches `pora_rhi.DrawInstance` (64B, align 16)
typedef struct {
    _Alignas(16) float pos_yaw[4];
    float scale_mesh[4];
    float albedo_rough[4];
    float metal_emit_flash[4];
} PoraDrawInstance; // 64 bytes

// Matches `pora_rhi.NanitePrevInstanceGpu` (32B, align 16)
typedef struct {
    _Alignas(16) float prev_pos_yaw[4];
    float prev_scale_pad[4];
} PoraNanitePrevInstanceGpu; // 32 bytes

// Matches `pora_rhi.SdfOccluderGpu` (32B, align 16)
typedef struct {
    _Alignas(16) float center_radius[4];
    float half_extents_kind[4];
} PoraSdfOccluderGpu; // 32 bytes

// Matches `pora_physics.DebrisChunkState` (64B)
typedef struct {
    float pos_x;
    float pos_y;
    float pos_z;
    float vel_x;
    float vel_y;
    float vel_z;
    float rot_x;
    float rot_y;
    float rot_z;
    float rot_w;
    float ang_x;
    float ang_y;
    float ang_z;
    uint32_t he_xy_mm;
    uint32_t he_z_mat_packed;
    uint32_t sleep_flags;
} PoraDebrisChunkState; // 64 bytes

// Matches `pora_physics.DebrisStepParams` (32B)
typedef struct {
    float gravity_y;
    float floor_y;
    float arena_half;
    float dt;
    uint32_t substeps;
    float lin_damp_rate;
    float ang_damp_rate;
    uint32_t flags;
} PoraDebrisStepParams; // 32 bytes

// Matches `pora_physics.FoliageTuftState` (56B)
typedef struct {
    float base_x;
    float base_y;
    float base_z;
    float height_m;
    float width_m;
    float yaw;
    float stiffness;
    float damping;
    float phase;
    float bend_x;
    float bend_z;
    float vel_x;
    float vel_z;
    float char_tint;
} PoraFoliageTuftState; // 56 bytes

// Matches `pora_physics.FoliageStepParams` (48B)
typedef struct {
    float wind_dir_x;
    float wind_dir_z;
    float wind_base_speed;
    float wind_gust_strength;
    float wind_gust_freq;
    float wind_turbulence;
    float time_s;
    float dt;
    float trample_x;
    float trample_z;
    float trample_radius;
    float trample_strength;
} PoraFoliageStepParams; // 48 bytes

static_assert(sizeof(PoraJobEntityIn) == 48, "PoraJobEntityIn must be 48 bytes");
static_assert(sizeof(PoraJobInstanceOut) == 64, "PoraJobInstanceOut must be 64 bytes");
static_assert(sizeof(PoraJobFrameParams) == 48, "PoraJobFrameParams must be 48 bytes");
static_assert(sizeof(PoraJobDispatchStats) == 32, "PoraJobDispatchStats must be 32 bytes");
static_assert(sizeof(PoraJobRuntimeMetrics) == 48, "PoraJobRuntimeMetrics must be 48 bytes");
static_assert(sizeof(PoraW9ActorAnimInput) == 64, "PoraW9ActorAnimInput must be 64 bytes");
static_assert(sizeof(PoraBoneMatGpu) == 48 && _Alignof(PoraBoneMatGpu) == 16, "PoraBoneMatGpu must be 48B align 16");
static_assert(sizeof(PoraActorCullInput) == 64, "PoraActorCullInput must be 64 bytes");
static_assert(sizeof(PoraSceneCullParams) == 48, "PoraSceneCullParams must be 48 bytes");
static_assert(sizeof(PoraSceneExtractSummary) == 16, "PoraSceneExtractSummary must be 16 bytes");
static_assert(sizeof(PoraDrawInstance) == 64 && _Alignof(PoraDrawInstance) == 16, "PoraDrawInstance must be 64B align 16");
static_assert(sizeof(PoraNanitePrevInstanceGpu) == 32 && _Alignof(PoraNanitePrevInstanceGpu) == 16, "PoraNanitePrevInstanceGpu must be 32B align 16");
static_assert(sizeof(PoraSdfOccluderGpu) == 32 && _Alignof(PoraSdfOccluderGpu) == 16, "PoraSdfOccluderGpu must be 32B align 16");
static_assert(sizeof(PoraDebrisChunkState) == 64, "PoraDebrisChunkState must be 64 bytes");
static_assert(sizeof(PoraDebrisStepParams) == 32, "PoraDebrisStepParams must be 32 bytes");
static_assert(sizeof(PoraFoliageTuftState) == 56, "PoraFoliageTuftState must be 56 bytes");
static_assert(sizeof(PoraFoliageStepParams) == 48, "PoraFoliageStepParams must be 48 bytes");

// ============================================================================
// Lock-Free Chase-Lev Work-Stealing Deque (cache-line isolated per worker)
// ============================================================================

typedef struct {
    _Alignas(64) _Atomic int64_t top;
    _Alignas(64) _Atomic int64_t bottom;
    _Alignas(64) uint32_t tasks[PORA_JOBS_DEQUE_CAP];
} PoraWorkDeque;

static int deque_pop(PoraWorkDeque *d, uint32_t *out_task) {
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_relaxed) - 1;
    atomic_store_explicit(&d->bottom, b, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t t = atomic_load_explicit(&d->top, memory_order_relaxed);
    if (t <= b) {
        uint32_t task = d->tasks[(uint64_t)b & PORA_JOBS_DEQUE_MASK];
        if (t == b) {
            int64_t expected = t;
            if (!atomic_compare_exchange_strong_explicit(
                    &d->top, &expected, t + 1,
                    memory_order_seq_cst, memory_order_relaxed)) {
                atomic_store_explicit(&d->bottom, t + 1, memory_order_relaxed);
                return 0;
            }
            atomic_store_explicit(&d->bottom, t + 1, memory_order_relaxed);
        }
        *out_task = task;
        return 1;
    }
    atomic_store_explicit(&d->bottom, t, memory_order_relaxed);
    return 0;
}

static int deque_steal(PoraWorkDeque *d, uint32_t *out_task) {
    int64_t t = atomic_load_explicit(&d->top, memory_order_acquire);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_acquire);
    if (t < b) {
        uint32_t task = d->tasks[(uint64_t)t & PORA_JOBS_DEQUE_MASK];
        int64_t expected = t;
        if (atomic_compare_exchange_strong_explicit(
                &d->top, &expected, t + 1,
                memory_order_seq_cst, memory_order_relaxed)) {
            *out_task = task;
            return 1;
        }
        return -1;
    }
    return 0;
}

// ============================================================================
// Thread Pool State, Pre-Allocated Compaction Scratch & Worker Loop
// ============================================================================

typedef struct PoraJobPool PoraJobPool;

typedef struct {
    PoraJobPool *pool;
    uint32_t worker_id;
} PoraWorkerArg;

struct PoraJobPool {
    uint32_t num_threads;  // Total execution threads including caller (1..16)
    uint32_t num_workers;  // Background OS threads = num_threads - 1

    // Current batch descriptor (written by caller before seq_cst batch_epoch store)
    PoraJobRangeFn active_fn;
    void *active_ctx;
    uint32_t active_item_count;
    uint32_t active_grain;
    uint32_t active_num_chunks;

    _Alignas(64) _Atomic uint64_t batch_epoch;
    _Alignas(64) _Atomic uint32_t shutdown;
    _Alignas(64) _Atomic uint32_t completed_chunks;
    _Alignas(64) _Atomic uint32_t workers_done;
    _Alignas(64) _Atomic uint32_t sleeping_workers;
    _Alignas(64) _Atomic uint32_t chunks_stolen;
    _Alignas(64) _Atomic uint32_t worker_active_mask;

    pora_mutex_t sleep_lock;
    pora_cond_t sleep_cv;
    pora_mutex_t dispatch_lock;

    PoraWorkDeque deques[PORA_JOBS_MAX_THREADS];
    pora_thread_t threads[PORA_JOBS_MAX_THREADS];
    PoraWorkerArg args[PORA_JOBS_MAX_THREADS];
    PoraJobDispatchStats last_stats;

    // Cumulative session telemetry (protected by dispatch_lock)
    uint64_t total_jobs_executed;
    uint64_t total_dispatches;
    uint64_t total_steals;
    uint64_t last_parallel_eval_us;

    // Pre-allocated zero-alloc chunk prefix-sum compaction scratch (32 KB)
    uint32_t compact_vis_counts[PORA_JOBS_COMPACT_MAX_CHUNKS];
    uint32_t compact_sdf_counts[PORA_JOBS_COMPACT_MAX_CHUNKS];
    uint32_t compact_vis_offsets[PORA_JOBS_COMPACT_MAX_CHUNKS];
    uint32_t compact_sdf_offsets[PORA_JOBS_COMPACT_MAX_CHUNKS];
};

static void pora_jobs_run_batch_for_worker(PoraJobPool *pool, uint32_t wid) {
    const uint32_t num_threads = pool->num_threads;
    const uint32_t num_chunks = pool->active_num_chunks;
    const uint32_t item_count = pool->active_item_count;
    const uint32_t grain = pool->active_grain;
    PoraJobRangeFn fn = pool->active_fn;
    void *ctx = pool->active_ctx;

    uint32_t did_work = 0u;
    uint32_t local_stolen = 0u;
    uint32_t victim_cursor = (wid + 1u) % num_threads;

    for (;;) {
        uint32_t chunk_id = 0u;
        int got = deque_pop(&pool->deques[wid], &chunk_id);
        int was_stolen = 0;

        if (!got) {
            for (uint32_t probe = 0u; probe < num_threads; probe++) {
                uint32_t v = (victim_cursor + probe) % num_threads;
                if (v == wid) continue;
                int s = deque_steal(&pool->deques[v], &chunk_id);
                if (s == 1) {
                    got = 1;
                    was_stolen = 1;
                    victim_cursor = (v + 1u) % num_threads;
                    break;
                }
            }
        }

        if (got) {
            did_work = 1u;
            if (was_stolen) local_stolen += 1u;
            uint32_t start = chunk_id * grain;
            uint32_t end = start + grain;
            if (end > item_count) end = item_count;
            if (start < end) {
                fn(start, end, wid, ctx);
            }
            (void)atomic_fetch_add_explicit(&pool->completed_chunks, 1u, memory_order_release);
        } else {
            if (atomic_load_explicit(&pool->completed_chunks, memory_order_acquire) >= num_chunks) {
                break;
            }
            pora_cpu_pause();
        }
    }

    if (did_work) {
        (void)atomic_fetch_or_explicit(&pool->worker_active_mask, (1u << wid), memory_order_relaxed);
    }
    if (local_stolen > 0u) {
        (void)atomic_fetch_add_explicit(&pool->chunks_stolen, local_stolen, memory_order_relaxed);
    }
}

static void pora_worker_loop(PoraJobPool *pool, uint32_t wid) {
    uint64_t seen_epoch = 0u;
    for (;;) {
        uint32_t spins = 0u;
        uint64_t ep = atomic_load_explicit(&pool->batch_epoch, memory_order_acquire);
        while (ep == seen_epoch && atomic_load_explicit(&pool->shutdown, memory_order_acquire) == 0u) {
            if (spins < PORA_JOBS_SPIN_ITERS) {
                pora_cpu_pause();
                spins++;
            } else {
                pora_sync_lock(&pool->sleep_lock);
                (void)atomic_fetch_add_explicit(&pool->sleeping_workers, 1u, memory_order_seq_cst);
                while (atomic_load_explicit(&pool->batch_epoch, memory_order_seq_cst) == seen_epoch
                       && atomic_load_explicit(&pool->shutdown, memory_order_seq_cst) == 0u) {
                    pora_sync_wait(&pool->sleep_cv, &pool->sleep_lock);
                }
                (void)atomic_fetch_sub_explicit(&pool->sleeping_workers, 1u, memory_order_seq_cst);
                pora_sync_unlock(&pool->sleep_lock);
                spins = 0u;
            }
            ep = atomic_load_explicit(&pool->batch_epoch, memory_order_acquire);
        }

        if (atomic_load_explicit(&pool->shutdown, memory_order_acquire) != 0u) {
            break;
        }

        seen_epoch = ep;
        pora_jobs_run_batch_for_worker(pool, wid);
        (void)atomic_fetch_add_explicit(&pool->workers_done, 1u, memory_order_release);
    }
}

#if defined(_WIN32)
static DWORD WINAPI pora_worker_entry(void *arg) {
    PoraWorkerArg *wa = (PoraWorkerArg *)arg;
    pora_worker_loop(wa->pool, wa->worker_id);
    return 0u;
}
#else
static void *pora_worker_entry(void *arg) {
    PoraWorkerArg *wa = (PoraWorkerArg *)arg;
    pora_worker_loop(wa->pool, wa->worker_id);
    return NULL;
}
#endif

static PoraJobPool *pora_pool_alloc_aligned64(void) {
    static_assert(_Alignof(PoraJobPool) == 64, "PoraJobPool must be 64-byte aligned");
    void *raw = NULL;
#if defined(_WIN32)
    raw = _aligned_malloc(sizeof(PoraJobPool), 64u);
#else
    if (posix_memalign(&raw, 64u, sizeof(PoraJobPool)) != 0) raw = NULL;
#endif
    if (!raw) return NULL;
    memset(raw, 0, sizeof(PoraJobPool));
    return (PoraJobPool *)raw;
}

static void pora_pool_free_aligned64(PoraJobPool *pool) {
    if (!pool) return;
#if defined(_WIN32)
    _aligned_free(pool);
#else
    free(pool);
#endif
}

// ============================================================================
// Core Hardware Topology, Pool Lifecycle & Persistent Session JobRuntime FFI
// ============================================================================

uint32_t pora_jobs_hw_cores(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    memset(&si, 0, sizeof(si));
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0u ? (uint32_t)si.dwNumberOfProcessors : 1u;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0L ? (uint32_t)n : 1u;
#endif
}

uint32_t pora_jobs_default_threads(void) {
    const char *env = getenv("PORA_THREADS");
    if (env && *env) {
        char *endp = NULL;
        unsigned long v = strtoul(env, &endp, 10);
        if (endp != env && v >= 1ul) {
            if (v > (unsigned long)PORA_JOBS_MAX_THREADS) v = PORA_JOBS_MAX_THREADS;
            return (uint32_t)v;
        }
    }
    uint32_t hw = pora_jobs_hw_cores();
    if (hw < 1u) return 1u;
    return hw > PORA_JOBS_DEFAULT_CAP ? PORA_JOBS_DEFAULT_CAP : hw;
}

uint64_t pora_jobs_pool_create(uint32_t requested_threads) {
    uint32_t nt = requested_threads == 0u ? pora_jobs_default_threads() : requested_threads;
    if (nt < 1u) nt = 1u;
    if (nt > PORA_JOBS_MAX_THREADS) nt = PORA_JOBS_MAX_THREADS;

    PoraJobPool *pool = pora_pool_alloc_aligned64();
    if (!pool) return 0u;

    pool->num_threads = nt;
    pool->num_workers = nt - 1u;
    atomic_init(&pool->batch_epoch, 0u);
    atomic_init(&pool->shutdown, 0u);
    atomic_init(&pool->completed_chunks, 0u);
    atomic_init(&pool->workers_done, 0u);
    atomic_init(&pool->sleeping_workers, 0u);
    atomic_init(&pool->chunks_stolen, 0u);
    atomic_init(&pool->worker_active_mask, 0u);
    pora_sync_init(&pool->sleep_lock, &pool->sleep_cv);
    pora_mutex_init(&pool->dispatch_lock);

    uint32_t started = 0u;
    for (uint32_t w = 1u; w < nt; w++) {
        pool->args[w].pool = pool;
        pool->args[w].worker_id = w;
#if defined(_WIN32)
        HANDLE h = CreateThread(NULL, 0u, pora_worker_entry, &pool->args[w], 0u, NULL);
        if (h == NULL) break;
        pool->threads[w] = h;
#else
        if (pthread_create(&pool->threads[w], NULL, pora_worker_entry, &pool->args[w]) != 0) {
            break;
        }
#endif
        started++;
    }

    if (started < pool->num_workers) {
        pool->num_workers = started;
        pool->num_threads = started + 1u;
    }
    return (uint64_t)(uintptr_t)pool;
}

uint32_t pora_jobs_pool_threads(uint64_t pool_handle) {
    if (pool_handle == 0u) return 0u;
    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;
    return pool->num_threads;
}

void pora_jobs_pool_last_stats(uint64_t pool_handle, PoraJobDispatchStats *out_stats) {
    if (!out_stats) return;
    if (pool_handle == 0u) {
        memset(out_stats, 0, sizeof(*out_stats));
        return;
    }
    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;
    pora_sync_lock(&pool->dispatch_lock);
    *out_stats = pool->last_stats;
    pora_sync_unlock(&pool->dispatch_lock);
}

void pora_jobs_pool_destroy(uint64_t pool_handle) {
    if (pool_handle == 0u) return;
    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;

    pora_sync_lock(&pool->sleep_lock);
    atomic_store_explicit(&pool->shutdown, 1u, memory_order_seq_cst);
    pora_sync_broadcast(&pool->sleep_cv);
    pora_sync_unlock(&pool->sleep_lock);

    for (uint32_t w = 1u; w <= pool->num_workers; w++) {
#if defined(_WIN32)
        (void)WaitForSingleObject(pool->threads[w], INFINITE);
        (void)CloseHandle(pool->threads[w]);
#else
        (void)pthread_join(pool->threads[w], NULL);
#endif
    }
    pora_mutex_destroy(&pool->dispatch_lock);
    pora_sync_destroy(&pool->sleep_lock, &pool->sleep_cv);
    pora_pool_free_aligned64(pool);
}

// Persistent session singleton `JobRuntime` (ref-counted, zero per-frame thread creation, zero orphan threads!)
static pora_mutex_t g_runtime_lock = PORA_MUTEX_STATIC_INIT;
static PoraJobPool *g_runtime_pool = NULL;
static uint32_t g_runtime_refcount = 0u;

uint64_t pora_jobs_runtime_acquire(uint32_t requested_threads) {
    pora_sync_lock(&g_runtime_lock);
    if (g_runtime_pool == NULL) {
        uint64_t h = pora_jobs_pool_create(requested_threads);
        if (h == 0u) {
            pora_sync_unlock(&g_runtime_lock);
            return 0u;
        }
        g_runtime_pool = (PoraJobPool *)(uintptr_t)h;
        g_runtime_refcount = 1u;
    } else {
        g_runtime_refcount += 1u;
    }
    uint64_t handle = (uint64_t)(uintptr_t)g_runtime_pool;
    pora_sync_unlock(&g_runtime_lock);
    return handle;
}

void pora_jobs_runtime_release(uint64_t pool_handle) {
    PoraJobPool *to_destroy = NULL;
    pora_sync_lock(&g_runtime_lock);
    if (g_runtime_pool != NULL && pool_handle == (uint64_t)(uintptr_t)g_runtime_pool) {
        if (g_runtime_refcount > 0u) {
            g_runtime_refcount -= 1u;
        }
        if (g_runtime_refcount == 0u) {
            to_destroy = g_runtime_pool;
            g_runtime_pool = NULL;
        }
    }
    pora_sync_unlock(&g_runtime_lock);
    if (to_destroy != NULL) {
        pora_jobs_pool_destroy((uint64_t)(uintptr_t)to_destroy);
    }
}

void pora_jobs_runtime_metrics(uint64_t pool_handle, PoraJobRuntimeMetrics *out_metrics) {
    if (!out_metrics) return;
    memset(out_metrics, 0, sizeof(*out_metrics));
    out_metrics->hw_cores = pora_jobs_hw_cores();
    if (pool_handle == 0u) return;

    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;
    pora_sync_lock(&pool->dispatch_lock);
    out_metrics->mt_worker_threads = pool->num_threads;
    out_metrics->active_workers_last = pool->last_stats.active_workers;
    out_metrics->jobs_executed = pool->total_jobs_executed;
    out_metrics->dispatches_total = pool->total_dispatches;
    out_metrics->steals = pool->total_steals;
    out_metrics->parallel_eval_us = pool->last_parallel_eval_us;
    pora_sync_unlock(&pool->dispatch_lock);
}

// ============================================================================
// Deterministic Lock-Free Work-Stealing `parallel_for` Dispatcher
// ============================================================================

// Internal unlocked dispatcher (caller MUST hold `pool->dispatch_lock`).
static uint32_t pora_jobs_parallel_for_locked(
    PoraJobPool *pool,
    uint32_t item_count,
    uint32_t grain_size,
    PoraJobRangeFn fn,
    void *ctx
) {
    if (!pool || item_count == 0u || !fn) return 0u;
    uint32_t nt = pool->num_threads;
    uint32_t grain = grain_size == 0u ? 64u : grain_size;

    uint32_t max_chunks = nt * (PORA_JOBS_DEQUE_CAP / 2u);
    uint32_t num_chunks = (item_count + grain - 1u) / grain;
    if (num_chunks > max_chunks) {
        grain = (item_count + max_chunks - 1u) / max_chunks;
        num_chunks = (item_count + grain - 1u) / grain;
    }

    uint64_t t0 = pora_jobs_now_us();

    if (nt == 1u || num_chunks <= 1u) {
        for (uint32_t c = 0u; c < num_chunks; c++) {
            uint32_t start = c * grain;
            uint32_t end = start + grain;
            if (end > item_count) end = item_count;
            fn(start, end, 0u, ctx);
        }
        uint64_t dt_us = pora_jobs_now_us() - t0;
        pool->last_stats.items_processed = item_count;
        pool->last_stats.chunks_total = num_chunks;
        pool->last_stats.chunks_stolen = 0u;
        pool->last_stats.active_workers = 1u;
        pool->last_stats.elapsed_us = dt_us;
        pool->last_stats.output_fnv64 = 0u;
        pool->total_jobs_executed += (uint64_t)item_count;
        pool->total_dispatches += 1u;
        pool->last_parallel_eval_us = dt_us;
        return item_count;
    }

    uint32_t per_worker_counts[PORA_JOBS_MAX_THREADS];
    memset(per_worker_counts, 0, sizeof(per_worker_counts));
    for (uint32_t c = 0u; c < num_chunks; c++) {
        uint32_t w = c % nt;
        uint32_t slot = per_worker_counts[w]++;
        pool->deques[w].tasks[slot & PORA_JOBS_DEQUE_MASK] = c;
    }
    for (uint32_t w = 0u; w < nt; w++) {
        atomic_store_explicit(&pool->deques[w].top, 0, memory_order_relaxed);
        atomic_store_explicit(&pool->deques[w].bottom, (int64_t)per_worker_counts[w], memory_order_relaxed);
    }

    pool->active_fn = fn;
    pool->active_ctx = ctx;
    pool->active_item_count = item_count;
    pool->active_grain = grain;
    pool->active_num_chunks = num_chunks;

    atomic_store_explicit(&pool->completed_chunks, 0u, memory_order_relaxed);
    atomic_store_explicit(&pool->workers_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&pool->chunks_stolen, 0u, memory_order_relaxed);
    atomic_store_explicit(&pool->worker_active_mask, 0u, memory_order_relaxed);

    uint64_t next_epoch = atomic_load_explicit(&pool->batch_epoch, memory_order_relaxed) + 1u;
    atomic_store_explicit(&pool->batch_epoch, next_epoch, memory_order_seq_cst);

    if (atomic_load_explicit(&pool->sleeping_workers, memory_order_seq_cst) > 0u) {
        pora_sync_lock(&pool->sleep_lock);
        pora_sync_broadcast(&pool->sleep_cv);
        pora_sync_unlock(&pool->sleep_lock);
    }

    pora_jobs_run_batch_for_worker(pool, 0u);

    uint32_t spins = 0u;
    while (atomic_load_explicit(&pool->workers_done, memory_order_acquire) < pool->num_workers) {
        if (spins < 1024u) {
            pora_cpu_pause();
            spins++;
        } else {
            pora_thread_yield();
        }
    }

    uint32_t mask = atomic_load_explicit(&pool->worker_active_mask, memory_order_relaxed);
    uint32_t active = 0u;
    while (mask != 0u) {
        active += (mask & 1u);
        mask >>= 1u;
    }

    uint32_t stolen = atomic_load_explicit(&pool->chunks_stolen, memory_order_relaxed);
    uint64_t dt_us = pora_jobs_now_us() - t0;

    pool->last_stats.items_processed = item_count;
    pool->last_stats.chunks_total = num_chunks;
    pool->last_stats.chunks_stolen = stolen;
    pool->last_stats.active_workers = active;
    pool->last_stats.elapsed_us = dt_us;
    pool->last_stats.output_fnv64 = 0u;
    pool->total_jobs_executed += (uint64_t)item_count;
    pool->total_dispatches += 1u;
    pool->total_steals += (uint64_t)stolen;
    pool->last_parallel_eval_us = dt_us;
    return item_count;
}

uint32_t pora_jobs_parallel_for(
    uint64_t pool_handle,
    uint32_t item_count,
    uint32_t grain_size,
    PoraJobRangeFn fn,
    void *ctx
) {
    if (pool_handle == 0u || item_count == 0u || !fn) return 0u;
    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;
    pora_sync_lock(&pool->dispatch_lock);
    uint32_t n = pora_jobs_parallel_for_locked(pool, item_count, grain_size, fn, ctx);
    pora_sync_unlock(&pool->dispatch_lock);
    return n;
}

// ============================================================================
// Shared Pure-IEEE-754 Deterministic Math (Bit-Exact Parity With Pure Blood!)
// ============================================================================

#define DET_PI 3.1415927f

static inline uint32_t pora_f32_bits(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline uint32_t fnv32_mix(uint32_t h, uint32_t v) {
    return (h ^ v) * 16777619u;
}

static inline uint64_t fnv64_mix(uint64_t h, uint64_t v) {
    return (h ^ v) * 0x00000100000001B3ULL;
}

static inline float det_min(float a, float b) { return a < b ? a : b; }
static inline float det_max(float a, float b) { return a > b ? a : b; }
static inline float det_clamp(float x, float lo, float hi) { return det_min(det_max(x, lo), hi); }
static inline float det_lerp(float a, float b, float t) { return a + (b - a) * t; }

static inline void det_sin_cos(float x_in, float *out_s, float *out_c) {
    if (!isfinite(x_in) || fabsf(x_in) > 1048576.0f) {
        *out_s = 0.0f;
        *out_c = 1.0f;
        return;
    }
    float q_f = floorf(x_in * 0.6366197466850281f + 0.5f);
    int32_t q = (int32_t)q_f;
    float r0 = x_in - q_f * 1.5703125f;
    float r1 = r0 - q_f * 0.0004837512969970703f;
    float r = r1 - q_f * 7.549790126404332e-8f;
    float r2 = r * r;

    float s = r * (1.0f + r2 * (-0.1666666716337204f
        + r2 * (0.008333331018686295f
        + r2 * (-0.0001984083282877691f
        + r2 * 2.7525562e-6f))));
    float c = 1.0f + r2 * (-0.5f
        + r2 * (0.0416666679084301f
        + r2 * (-0.0013888889225199819f
        + r2 * 2.4801587e-5f)));

    uint32_t quad = ((uint32_t)q) & 3u;
    if (quad == 0u) {
        *out_s = s;
        *out_c = c;
    } else if (quad == 1u) {
        *out_s = c;
        *out_c = -s;
    } else if (quad == 2u) {
        *out_s = -s;
        *out_c = -c;
    } else {
        *out_s = -c;
        *out_c = s;
    }
}

static inline float det_sin(float x) {
    float s = 0.0f, c = 1.0f;
    det_sin_cos(x, &s, &c);
    return s;
}

// ============================================================================
// Wave 9 Production Kernel #1: Parallel 16j Hero / 12j Enemy DualQuat FK +
// Rolling-Terrain 2-Bone Foot-Locking IK + Upper-Body Aim-Yaw Twist
// (100% Bit-Identical to `pora_anim.eval_w9_actor_poses_batch_serial`!)
// ============================================================================

#define ANIM_MAX_JOINTS           16u
#define W9_HERO_JOINT_COUNT       16u
#define W9_ENEMY_JOINT_COUNT      12u
#define W9_ARCHETYPE_COUNT         5u

// 16-Joint Hero Rig Constants (matches `pora_rhi` / `pora_anim/skeleton.blood`)
#define W9_JOINT_PELVIS            0u
#define W9_JOINT_SPINE_LOWER       1u
#define W9_JOINT_SPINE_UPPER       2u
#define W9_JOINT_HEAD              3u
#define W9_JOINT_L_UPPER_ARM       4u
#define W9_JOINT_L_FOREARM         5u
#define W9_JOINT_R_UPPER_ARM       6u
#define W9_JOINT_R_FOREARM         7u
#define W9_JOINT_L_THIGH           8u
#define W9_JOINT_L_SHIN            9u
#define W9_JOINT_L_FOOT           10u
#define W9_JOINT_R_THIGH          11u
#define W9_JOINT_R_SHIN           12u
#define W9_JOINT_R_FOOT           13u
#define W9_JOINT_R_WEAPON_SOCKET  14u
#define W9_JOINT_L_WEAPON_SOCKET  15u

// 12-Joint Organic Enemy Rig Constants (matches `pora_rhi` / `pora_anim/skeleton.blood`)
#define W9_EJOINT_PELVIS           0u
#define W9_EJOINT_SPINE            1u
#define W9_EJOINT_HEAD             2u
#define W9_EJOINT_L_UPPER_ARM      3u
#define W9_EJOINT_L_FOREARM        4u
#define W9_EJOINT_R_UPPER_ARM      5u
#define W9_EJOINT_R_FOREARM        6u
#define W9_EJOINT_L_THIGH          7u
#define W9_EJOINT_L_SHIN           8u
#define W9_EJOINT_R_THIGH          9u
#define W9_EJOINT_R_SHIN          10u
#define W9_EJOINT_JAW_TAIL        11u

#define ANIM_ARCH_HERO                 0u
#define ANIM_ARCH_ASH_STALKER          1u
#define ANIM_ARCH_DREAD_RAVAGER        2u
#define ANIM_ARCH_BRIMSTONE_COLOSSUS   3u
#define ANIM_ARCH_MIRE_WRAITH          4u

#define ACTION_TAG_LOCOMOTION          0u
#define ACTION_TAG_COMBO_1             2u
#define ACTION_TAG_COMBO_2             3u
#define ACTION_TAG_COMBO_3             4u
#define ACTION_TAG_HEAVY_RMB           5u
#define ACTION_TAG_HIT_FLINCH         10u
#define ACTION_TAG_DEATH              12u
#define MM_ACTION_TAG_COUNT           13u

#define BIOME_ASHEN_HIGHLANDS          0u
#define BIOME_SUNKEN_MIRE              1u
#define BIOME_OBSIDIAN_CATACOMBS       2u
#define W10_DEFAULT_WORLD_SEED         2026ULL
#define WFC_CELL_SIZE_M                32.0f

#define DET_TAU                        6.2831854820251465f

#define ANIM_FLAG_FOOT_IK         1u
#define ANIM_FLAG_NORMALIZED_MESH 2u
#define ANIM_BONE_OFFSET_NONE     0xFFFFFFFFu

typedef struct { float x, y, z; } DetVec3;
typedef struct { float x, y, z, w; } DetQuat;
typedef struct { DetQuat real; DetQuat dual; } DetDualQuat;
typedef struct { DetVec3 trans; DetQuat rot; } DetJointPose;

typedef struct {
    int32_t parent;
    DetVec3 rest_local_pos;
    DetVec3 rest_model_pos;
} DetJointDesc;

typedef struct {
    uint32_t archetype;
    uint32_t joint_count;
    DetJointDesc joints[ANIM_MAX_JOINTS];
    DetDualQuat inv_bind_dq[ANIM_MAX_JOINTS];
    DetVec3 mesh_scale;
    DetVec3 mesh_center_offset;
    float foot_sole_offset_y;
    uint32_t spine_lower_joint;
    uint32_t spine_upper_joint;
    uint32_t head_joint;
    uint32_t l_thigh_joint;
    uint32_t l_shin_joint;
    int32_t l_foot_joint;
    uint32_t r_thigh_joint;
    uint32_t r_shin_joint;
    int32_t r_foot_joint;
    DetVec3 l_shin_tip_local;
    DetVec3 r_shin_tip_local;
    float thigh_len;
    float shin_len;
    float knee_pole_z;
} DetSkeleton;

typedef struct {
    uint32_t joint_count;
    DetJointPose local[ANIM_MAX_JOINTS];
    DetDualQuat model_dq[ANIM_MAX_JOINTS];
    DetDualQuat skin_dq[ANIM_MAX_JOINTS];
    PoraBoneMatGpu skin_mats[ANIM_MAX_JOINTS];
} DetSkeletonPose;

static inline DetVec3 v3_new(float x, float y, float z) { DetVec3 v = { x, y, z }; return v; }
static inline DetVec3 v3_add(DetVec3 a, DetVec3 b) { return v3_new(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline DetVec3 v3_sub(DetVec3 a, DetVec3 b) { return v3_new(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline DetVec3 v3_scale(DetVec3 a, float s) { return v3_new(a.x * s, a.y * s, a.z * s); }
static inline float v3_dot(DetVec3 a, DetVec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline DetVec3 v3_cross(DetVec3 a, DetVec3 b) {
    return v3_new(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline float v3_len_sq(DetVec3 a) { return v3_dot(a, a); }
static inline float v3_len(DetVec3 a) { return sqrtf(v3_len_sq(a)); }
static inline float v3_dist(DetVec3 a, DetVec3 b) { return v3_len(v3_sub(a, b)); }
static inline int v3_is_finite(DetVec3 a) { return isfinite(a.x) && isfinite(a.y) && isfinite(a.z); }
static inline DetVec3 v3_norm_or_zero(DetVec3 a) {
    float l = v3_len(a);
    if (l > 1.0e-6f) {
        return v3_scale(a, 1.0f / l);
    }
    return v3_new(0.0f, 0.0f, 0.0f);
}

static inline DetQuat q_id(void) { DetQuat q = { 0.0f, 0.0f, 0.0f, 1.0f }; return q; }
static inline float q_dot(DetQuat a, DetQuat b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
static inline DetQuat q_neg(DetQuat q) { DetQuat r = { -q.x, -q.y, -q.z, -q.w }; return r; }
static inline DetQuat q_add(DetQuat a, DetQuat b) { DetQuat r = { a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w }; return r; }
static inline DetQuat q_scale(DetQuat q, float s) { DetQuat r = { q.x * s, q.y * s, q.z * s, q.w * s }; return r; }
static inline DetQuat q_conj(DetQuat q) { DetQuat r = { -q.x, -q.y, -q.z, q.w }; return r; }

static inline DetQuat q_norm(DetQuat q) {
    float n2 = q_dot(q, q);
    if (n2 > 1.0e-12f && isfinite(n2)) {
        float inv = 1.0f / sqrtf(n2);
        DetQuat r = { q.x * inv, q.y * inv, q.z * inv, q.w * inv };
        return r;
    }
    return q_id();
}

static inline DetQuat q_mul(DetQuat a, DetQuat b) {
    DetQuat r = {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    };
    return r;
}

static inline DetQuat q_from_euler_xyz(float pitch_x, float yaw_y, float roll_z) {
    float sp = 0.0f, cp = 1.0f, sy = 0.0f, cy = 1.0f, sr = 0.0f, cr = 1.0f;
    det_sin_cos(pitch_x * 0.5f, &sp, &cp);
    det_sin_cos(yaw_y * 0.5f, &sy, &cy);
    det_sin_cos(roll_z * 0.5f, &sr, &cr);
    DetQuat qx = { sp, 0.0f, 0.0f, cp };
    DetQuat qy = { 0.0f, sy, 0.0f, cy };
    DetQuat qz = { 0.0f, 0.0f, sr, cr };
    return q_norm(q_mul(qy, q_mul(qx, qz)));
}

static inline DetVec3 q_rot_v3(DetQuat q, DetVec3 v) {
    DetVec3 qv = v3_new(q.x, q.y, q.z);
    DetVec3 t = v3_scale(v3_cross(qv, v), 2.0f);
    return v3_add(v3_add(v, v3_scale(t, q.w)), v3_cross(qv, t));
}

static inline DetQuat q_from_to(DetVec3 from_dir, DetVec3 to_dir) {
    DetVec3 a = v3_norm_or_zero(from_dir);
    DetVec3 b = v3_norm_or_zero(to_dir);
    if (v3_len_sq(a) < 1.0e-8f || v3_len_sq(b) < 1.0e-8f) {
        return q_id();
    }
    float d = det_clamp(v3_dot(a, b), -1.0f, 1.0f);
    if (d > 0.999999f) {
        return q_id();
    }
    if (d < -0.999999f) {
        DetVec3 ortho = v3_cross(v3_new(1.0f, 0.0f, 0.0f), a);
        DetVec3 axis = v3_len_sq(ortho) > 1.0e-6f
            ? v3_norm_or_zero(ortho)
            : v3_norm_or_zero(v3_cross(v3_new(0.0f, 1.0f, 0.0f), a));
        DetQuat r = { axis.x, axis.y, axis.z, 0.0f };
        return r;
    }
    DetVec3 c = v3_cross(a, b);
    DetQuat r = { c.x, c.y, c.z, 1.0f + d };
    return q_norm(r);
}

static inline DetQuat q_nlerp(DetQuat a, DetQuat b, float t_in) {
    float t = det_clamp(t_in, 0.0f, 1.0f);
    DetQuat bh = q_dot(a, b) < 0.0f ? q_neg(b) : b;
    float inv_t = 1.0f - t;
    DetQuat r = {
        a.x * inv_t + bh.x * t,
        a.y * inv_t + bh.y * t,
        a.z * inv_t + bh.z * t,
        a.w * inv_t + bh.w * t
    };
    return q_norm(r);
}

static inline DetDualQuat dq_id(void) {
    DetDualQuat d = { { 0.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
    return d;
}

static inline DetDualQuat dq_from_rot_trans(DetQuat rot, DetVec3 trans) {
    DetQuat r = q_norm(rot);
    DetQuat dual = {
        0.5f * (trans.x * r.w + trans.y * r.z - trans.z * r.y),
        0.5f * (-trans.x * r.z + trans.y * r.w + trans.z * r.x),
        0.5f * (trans.x * r.y - trans.y * r.x + trans.z * r.w),
        -0.5f * (trans.x * r.x + trans.y * r.y + trans.z * r.z)
    };
    DetDualQuat dq = { r, dual };
    return dq;
}

static inline DetDualQuat dq_norm(DetDualQuat dq) {
    float n2 = q_dot(dq.real, dq.real);
    if (n2 < 1.0e-12f || !isfinite(n2)) {
        return dq_id();
    }
    float inv = 1.0f / sqrtf(n2);
    DetQuat r = q_scale(dq.real, inv);
    DetQuat d0 = q_scale(dq.dual, inv);
    float rd = q_dot(r, d0);
    DetQuat d = { d0.x - r.x * rd, d0.y - r.y * rd, d0.z - r.z * rd, d0.w - r.w * rd };
    DetDualQuat out = { r, d };
    return out;
}

static inline DetDualQuat dq_mul(DetDualQuat a, DetDualQuat b) {
    DetQuat r = q_mul(a.real, b.real);
    DetQuat d = q_add(q_mul(a.real, b.dual), q_mul(a.dual, b.real));
    DetDualQuat out = { r, d };
    return dq_norm(out);
}

static inline DetVec3 dq_translation(DetDualQuat dq_in) {
    DetDualQuat dq = dq_norm(dq_in);
    DetQuat r = dq.real;
    DetQuat d = dq.dual;
    return v3_new(
        2.0f * (r.w * d.x - d.w * r.x + r.y * d.z - r.z * d.y),
        2.0f * (r.w * d.y - d.w * r.y + r.z * d.x - r.x * d.z),
        2.0f * (r.w * d.z - d.w * r.z + r.x * d.y - r.y * d.x)
    );
}

static inline DetVec3 dq_transform_point(DetDualQuat dq_in, DetVec3 p) {
    DetDualQuat dq = dq_norm(dq_in);
    return v3_add(q_rot_v3(dq.real, p), dq_translation(dq));
}

static inline PoraBoneMatGpu bm_id(void) {
    PoraBoneMatGpu m = {
        .row0 = { 1.0f, 0.0f, 0.0f, 0.0f },
        .row1 = { 0.0f, 1.0f, 0.0f, 0.0f },
        .row2 = { 0.0f, 0.0f, 1.0f, 0.0f }
    };
    return m;
}

// Exact match to `pora_rhi.DualQuatGpu.to_bone_mat`
static inline PoraBoneMatGpu dq_to_bone_mat(DetDualQuat dq) {
    float r0 = dq.real.x, r1 = dq.real.y, r2 = dq.real.z, r3 = dq.real.w;
    float d0 = dq.dual.x, d1 = dq.dual.y, d2 = dq.dual.z, d3 = dq.dual.w;
    float n2 = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    if (n2 < 1.0e-12f) return bm_id();
    float inv = 1.0f / sqrtf(n2);
    float rx = r0 * inv, ry = r1 * inv, rz = r2 * inv, rw = r3 * inv;
    float dx0 = d0 * inv, dy0 = d1 * inv, dz0 = d2 * inv, dw0 = d3 * inv;
    float rd = rx * dx0 + ry * dy0 + rz * dz0 + rw * dw0;
    float dx = dx0 - rx * rd;
    float dy = dy0 - ry * rd;
    float dz = dz0 - rz * rd;
    float dw = dw0 - rw * rd;

    float tx = 2.0f * (rw * dx - dw * rx + ry * dz - rz * dy);
    float ty = 2.0f * (rw * dy - dw * ry + rz * dx - rx * dz);
    float tz = 2.0f * (rw * dz - dw * rz + rx * dy - ry * dx);

    float xx = rx * rx, yy = ry * ry, zz = rz * rz;
    float xy = rx * ry, xz = rx * rz, yz = ry * rz;
    float wx = rw * rx, wy = rw * ry, wz = rw * rz;

    PoraBoneMatGpu m = {
        .row0 = { 1.0f - 2.0f * (yy + zz), 2.0f * (xy - wz), 2.0f * (xz + wy), tx },
        .row1 = { 2.0f * (xy + wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz - wx), ty },
        .row2 = { 2.0f * (xz - wy), 2.0f * (yz + wx), 1.0f - 2.0f * (xx + yy), tz }
    };
    return m;
}

static inline PoraBoneMatGpu bm_to_norm_mesh_space(PoraBoneMatGpu m, DetVec3 mesh_scale, DetVec3 center_m) {
    float sx = det_max(mesh_scale.x, 1.0e-4f);
    float sy = det_max(mesh_scale.y, 1.0e-4f);
    float sz = det_max(mesh_scale.z, 1.0e-4f);
    float ix = 1.0f / sx, iy = 1.0f / sy, iz = 1.0f / sz;
    float tx = (m.row0[0] * center_m.x + m.row0[1] * center_m.y + m.row0[2] * center_m.z + m.row0[3] - center_m.x) * ix;
    float ty = (m.row1[0] * center_m.x + m.row1[1] * center_m.y + m.row1[2] * center_m.z + m.row1[3] - center_m.y) * iy;
    float tz = (m.row2[0] * center_m.x + m.row2[1] * center_m.y + m.row2[2] * center_m.z + m.row2[3] - center_m.z) * iz;
    PoraBoneMatGpu out = {
        .row0 = { m.row0[0], m.row0[1] * (sy * ix), m.row0[2] * (sz * ix), tx },
        .row1 = { m.row1[0] * (sx * iy), m.row1[1], m.row1[2] * (sz * iy), ty },
        .row2 = { m.row2[0] * (sx * iz), m.row2[1] * (sy * iz), m.row2[2], tz }
    };
    return out;
}

static void det_finalize_skeleton(
    DetSkeleton *sk,
    uint32_t archetype,
    uint32_t joint_count,
    const int32_t parents[ANIM_MAX_JOINTS],
    const DetVec3 rest_model[ANIM_MAX_JOINTS],
    DetVec3 mesh_scale,
    DetVec3 mesh_center_offset,
    float foot_sole_offset_y,
    uint32_t spine_lower_joint,
    uint32_t spine_upper_joint,
    uint32_t head_joint,
    uint32_t l_thigh_joint,
    uint32_t l_shin_joint,
    int32_t l_foot_joint,
    uint32_t r_thigh_joint,
    uint32_t r_shin_joint,
    int32_t r_foot_joint,
    DetVec3 l_shin_tip_local,
    DetVec3 r_shin_tip_local,
    float knee_pole_z
) {
    memset(sk, 0, sizeof(*sk));
    sk->archetype = archetype;
    sk->joint_count = joint_count;
    for (uint32_t i = 0u; i < ANIM_MAX_JOINTS; i++) {
        sk->joints[i].parent = -1;
        sk->inv_bind_dq[i] = dq_id();
    }
    for (uint32_t i = 0u; i < joint_count; i++) {
        int32_t p = parents[i];
        DetVec3 mp = rest_model[i];
        DetVec3 lp = p >= 0 ? v3_sub(mp, rest_model[p]) : mp;
        sk->joints[i].parent = p;
        sk->joints[i].rest_local_pos = lp;
        sk->joints[i].rest_model_pos = mp;
        sk->inv_bind_dq[i].real = q_id();
        sk->inv_bind_dq[i].dual.x = -0.5f * mp.x;
        sk->inv_bind_dq[i].dual.y = -0.5f * mp.y;
        sk->inv_bind_dq[i].dual.z = -0.5f * mp.z;
        sk->inv_bind_dq[i].dual.w = 0.0f;
    }
    sk->thigh_len = v3_len(v3_sub(rest_model[l_shin_joint], rest_model[l_thigh_joint]));
    sk->shin_len = l_foot_joint >= 0
        ? v3_len(v3_sub(rest_model[l_foot_joint], rest_model[l_shin_joint]))
        : v3_len(l_shin_tip_local);
    sk->mesh_scale = mesh_scale;
    sk->mesh_center_offset = mesh_center_offset;
    sk->foot_sole_offset_y = foot_sole_offset_y;
    sk->spine_lower_joint = spine_lower_joint;
    sk->spine_upper_joint = spine_upper_joint;
    sk->head_joint = head_joint;
    sk->l_thigh_joint = l_thigh_joint;
    sk->l_shin_joint = l_shin_joint;
    sk->l_foot_joint = l_foot_joint;
    sk->r_thigh_joint = r_thigh_joint;
    sk->r_shin_joint = r_shin_joint;
    sk->r_foot_joint = r_foot_joint;
    sk->l_shin_tip_local = l_shin_tip_local;
    sk->r_shin_tip_local = r_shin_tip_local;
    sk->knee_pole_z = knee_pole_z;
}

static void det_make_enemy_12(
    DetSkeleton *sk,
    uint32_t archetype,
    const DetVec3 rest_model[ANIM_MAX_JOINTS],
    DetVec3 mesh_scale,
    DetVec3 mesh_center_offset,
    float foot_sole_offset_y,
    DetVec3 l_shin_tip_local,
    DetVec3 r_shin_tip_local,
    float knee_pole_z,
    int32_t jaw_parent
) {
    const int32_t parents[ANIM_MAX_JOINTS] = {
        -1, 0, 1, 1, 3, 1, 5, 0, 7, 0, 9, jaw_parent, -1, -1, -1, -1
    };
    det_finalize_skeleton(
        sk, archetype, W9_ENEMY_JOINT_COUNT, parents, rest_model,
        mesh_scale, mesh_center_offset, foot_sole_offset_y,
        W9_EJOINT_SPINE, W9_EJOINT_SPINE, W9_EJOINT_HEAD,
        W9_EJOINT_L_THIGH, W9_EJOINT_L_SHIN, -1,
        W9_EJOINT_R_THIGH, W9_EJOINT_R_SHIN, -1,
        l_shin_tip_local, r_shin_tip_local, knee_pole_z
    );
}

// Mirrors all 5 Wave 9 skeletons 1:1 from `packages/pora_anim/skeleton.blood`
static void det_build_all_skeletons(DetSkeleton skels[W9_ARCHETYPE_COUNT]) {
    // 0: Wave 9 16-Joint Hero Skeleton
    const int32_t hero_p[ANIM_MAX_JOINTS] = {
        -1, 0, 1, 2, 2, 4, 2, 6, 0, 8, 9, 0, 11, 12, 7, 5
    };
    const DetVec3 hero_m[ANIM_MAX_JOINTS] = {
        {  0.00f, 0.96f,  0.00f }, // 0: PELVIS
        {  0.00f, 1.16f,  0.00f }, // 1: SPINE_LOWER
        {  0.00f, 1.40f,  0.00f }, // 2: SPINE_UPPER
        {  0.00f, 1.68f, -0.02f }, // 3: HEAD
        { -0.29f, 1.44f,  0.01f }, // 4: L_UPPER_ARM
        { -0.34f, 1.16f, -0.08f }, // 5: L_FOREARM
        {  0.29f, 1.44f,  0.01f }, // 6: R_UPPER_ARM
        {  0.34f, 1.16f, -0.08f }, // 7: R_FOREARM
        { -0.14f, 0.92f,  0.00f }, // 8: L_THIGH
        { -0.15f, 0.51f, -0.02f }, // 9: L_SHIN
        { -0.15f, 0.10f,  0.01f }, // 10: L_FOOT (W9_HERO_FOOT_SOLE_Y)
        {  0.14f, 0.92f,  0.00f }, // 11: R_THIGH
        {  0.15f, 0.51f, -0.02f }, // 12: R_SHIN
        {  0.15f, 0.10f,  0.01f }, // 13: R_FOOT (W9_HERO_FOOT_SOLE_Y)
        {  0.35f, 1.02f, -0.32f }, // 14: R_WEAPON_SOCKET
        { -0.35f, 1.02f, -0.32f }  // 15: L_WEAPON_SOCKET
    };
    det_finalize_skeleton(
        &skels[0], ANIM_ARCH_HERO, W9_HERO_JOINT_COUNT, hero_p, hero_m,
        v3_new(1.10f, 1.92f, 0.90f), v3_new(0.0f, 0.96f, 0.0f), 0.10f,
        W9_JOINT_SPINE_LOWER, W9_JOINT_SPINE_UPPER, W9_JOINT_HEAD,
        W9_JOINT_L_THIGH, W9_JOINT_L_SHIN, (int32_t)W9_JOINT_L_FOOT,
        W9_JOINT_R_THIGH, W9_JOINT_R_SHIN, (int32_t)W9_JOINT_R_FOOT,
        v3_new(0.0f, -0.41f, 0.03f), v3_new(0.0f, -0.41f, 0.03f), -1.0f
    );

    // 1: 12-Joint Sinewy Ash Stalker Predator Skeleton
    const DetVec3 stalker_m[ANIM_MAX_JOINTS] = {
        {  0.00f, 0.72f,  0.40f }, {  0.00f, 0.96f, -0.08f }, {  0.00f, 1.12f, -0.46f },
        { -0.28f, 0.98f, -0.22f }, { -0.38f, 0.48f, -0.44f }, {  0.28f, 0.98f, -0.22f },
        {  0.38f, 0.48f, -0.44f }, { -0.20f, 0.78f,  0.28f }, { -0.26f, 0.36f,  0.34f },
        {  0.20f, 0.78f,  0.28f }, {  0.26f, 0.36f,  0.34f }, {  0.00f, 1.00f, -0.52f },
        { 0 }, { 0 }, { 0 }, { 0 }
    };
    det_make_enemy_12(
        &skels[1], ANIM_ARCH_ASH_STALKER, stalker_m,
        v3_new(1.00f, 1.40f, 1.65f), v3_new(0.00f, 0.70f, -0.15f), 0.04f,
        v3_new(0.02f, -0.32f, -0.32f), v3_new(-0.02f, -0.32f, -0.32f), 1.0f, 2
    );

    // 2: 12-Joint Horned Dread Ravager Berserker Skeleton
    const DetVec3 ravager_m[ANIM_MAX_JOINTS] = {
        {  0.00f, 1.08f,  0.00f }, {  0.00f, 1.56f, -0.04f }, {  0.00f, 2.04f, -0.20f },
        { -0.54f, 1.76f, -0.04f }, { -0.62f, 1.18f, -0.22f }, {  0.54f, 1.76f, -0.04f },
        {  0.62f, 1.18f, -0.22f }, { -0.26f, 1.00f,  0.00f }, { -0.29f, 0.50f, -0.02f },
        {  0.26f, 1.00f,  0.00f }, {  0.29f, 0.50f, -0.02f }, {  0.00f, 1.92f, -0.32f },
        { 0 }, { 0 }, { 0 }, { 0 }
    };
    det_make_enemy_12(
        &skels[2], ANIM_ARCH_DREAD_RAVAGER, ravager_m,
        v3_new(1.65f, 2.70f, 2.00f), v3_new(0.00f, 1.35f, -0.50f), 0.08f,
        v3_new(-0.01f, -0.42f, -0.06f), v3_new(0.01f, -0.42f, -0.06f), -1.0f, 2
    );

    // 3: 12-Joint 4.4m Volcanic Brimstone Colossus World Boss Skeleton
    const DetVec3 colossus_m[ANIM_MAX_JOINTS] = {
        {  0.00f, 1.72f,  0.00f }, {  0.00f, 2.75f, -0.10f }, {  0.00f, 3.68f, -0.40f },
        { -1.22f, 2.86f, -0.06f }, { -1.46f, 1.66f, -0.34f }, {  1.22f, 2.86f, -0.06f },
        {  1.46f, 1.66f, -0.34f }, { -0.56f, 1.56f,  0.00f }, { -0.60f, 0.72f,  0.02f },
        {  0.56f, 1.56f,  0.00f }, {  0.60f, 0.72f,  0.02f }, {  0.00f, 3.30f, -0.56f },
        { 0 }, { 0 }, { 0 }, { 0 }
    };
    det_make_enemy_12(
        &skels[3], ANIM_ARCH_BRIMSTONE_COLOSSUS, colossus_m,
        v3_new(3.50f, 4.40f, 2.50f), v3_new(0.00f, 2.20f, -0.15f), 0.14f,
        v3_new(-0.02f, -0.58f, -0.12f), v3_new(0.02f, -0.58f, -0.12f), -1.0f, 2
    );

    // 4: 12-Joint Hooded Sunken Mire Wraith Revenant Skeleton
    const DetVec3 wraith_m[ANIM_MAX_JOINTS] = {
        {  0.00f, 1.00f,  0.00f }, {  0.00f, 1.56f, -0.04f }, {  0.00f, 1.92f, -0.12f },
        { -0.36f, 1.68f, -0.04f }, { -0.54f, 1.24f, -0.44f }, {  0.36f, 1.68f, -0.04f },
        {  0.54f, 1.24f, -0.44f }, { -0.22f, 0.68f,  0.00f }, { -0.28f, 0.38f,  0.12f },
        {  0.22f, 0.68f,  0.00f }, {  0.28f, 0.38f,  0.12f }, {  0.00f, 0.36f,  0.18f },
        { 0 }, { 0 }, { 0 }, { 0 }
    };
    det_make_enemy_12(
        &skels[4], ANIM_ARCH_MIRE_WRAITH, wraith_m,
        v3_new(1.40f, 2.30f, 2.40f), v3_new(0.00f, 1.15f, 0.08f), 0.08f,
        v3_new(-0.04f, -0.30f, 0.14f), v3_new(0.04f, -0.30f, 0.14f), -1.0f, 0
    );
}

static inline void det_pose_reset_to_bind(DetSkeletonPose *pose, const DetSkeleton *sk) {
    pose->joint_count = sk->joint_count;
    DetDualQuat id_dq = dq_id();
    PoraBoneMatGpu id_bm = bm_id();
    for (uint32_t i = 0u; i < sk->joint_count; i++) {
        pose->local[i].trans = sk->joints[i].rest_local_pos;
        pose->local[i].rot = q_id();
        pose->model_dq[i] = dq_from_rot_trans(q_id(), sk->joints[i].rest_model_pos);
        pose->skin_dq[i] = id_dq;
        pose->skin_mats[i] = id_bm;
    }
}

// ============================================================================
// Wave 9 Frozen Terrain Field Mirror (`packages/pora_math/terrain_field.blood`)
// ============================================================================

static inline float tf_smooth01(float t) {
    float x = det_clamp(t, 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

static inline float tf_smoothstep_asc(float e0, float e1, float x) {
    float span = det_max(e1 - e0, 1.0e-5f);
    return tf_smooth01((x - e0) / span);
}

static inline uint32_t tf_hash2_u32(uint32_t ix, uint32_t iz, uint32_t seed) {
    uint32_t h = (ix * 374761393u) ^ (iz * 668265263u) ^ (seed * 2246822519u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

static inline float tf_value_noise_2d(float x, float z, uint32_t seed) {
    float fx = floorf(x);
    float fz = floorf(z);
    uint32_t ix = (uint32_t)(int32_t)fx;
    uint32_t iz = (uint32_t)(int32_t)fz;
    float tx = x - fx;
    float tz = z - fz;
    float ux = tx * tx * (3.0f - 2.0f * tx);
    float uz = tz * tz * (3.0f - 2.0f * tz);

    const float inv = 1.0f / 16777215.0f;
    float v00 = (float)(tf_hash2_u32(ix,      iz,      seed) & 0x00FFFFFFu) * inv;
    float v10 = (float)(tf_hash2_u32(ix + 1u, iz,      seed) & 0x00FFFFFFu) * inv;
    float v01 = (float)(tf_hash2_u32(ix,      iz + 1u, seed) & 0x00FFFFFFu) * inv;
    float v11 = (float)(tf_hash2_u32(ix + 1u, iz + 1u, seed) & 0x00FFFFFFu) * inv;

    float a = v00 + (v10 - v00) * ux;
    float b = v01 + (v11 - v01) * ux;
    return (a + (b - a) * uz) * 2.0f - 1.0f;
}

static float tf_fbm4(float x, float z, uint32_t seed) {
    float sum = 0.0f;
    float amp = 0.52f;
    float px = x;
    float pz = z;
    for (uint32_t oct = 0u; oct < 4u; oct++) {
        sum = sum + amp * tf_value_noise_2d(px, pz, seed + oct * 97u);
        float nx = (px * 0.80f - pz * 0.60f) * 2.03f + 13.7f;
        float nz = (px * 0.60f + pz * 0.80f) * 2.03f - 9.1f;
        px = nx;
        pz = nz;
        amp = amp * 0.50f;
    }
    return sum;
}

static float tf_ridged3(float x, float z, uint32_t seed) {
    float sum = 0.0f;
    float amp = 0.58f;
    float px = x;
    float pz = z;
    for (uint32_t oct = 0u; oct < 3u; oct++) {
        float r = 1.0f - fabsf(tf_value_noise_2d(px, pz, seed + oct * 131u));
        sum = sum + amp * r * r;
        float nx = (px * 0.80f + pz * 0.60f) * 2.08f - 5.3f;
        float nz = (-px * 0.60f + pz * 0.80f) * 2.08f + 11.9f;
        px = nx;
        pz = nz;
        amp = amp * 0.48f;
    }
    return det_clamp(sum, 0.0f, 1.25f);
}

// Blood `std.f32.{sin,cos,lerp}` evaluate via f64 libm/arithmetic and narrow to f32.
static inline float tf_sin(float x) { return (float)sin((double)x); }
static inline float tf_cos(float x) { return (float)cos((double)x); }

static float tf_highlands_trail_mask(float x, float z) {
    float bend_a = 14.0f * tf_sin(z * 0.024f) + 5.5f * tf_cos(z * 0.061f);
    float d_a = fabsf(x - z * 0.72f - bend_a);
    float bend_b = 12.0f * tf_sin(x * 0.027f + 1.1f);
    float d_b = fabsf(z + x * 0.85f - bend_b);
    float d_min = det_min(d_a, d_b);
    return 1.0f - tf_smoothstep_asc(2.6f, 8.8f, d_min);
}

static float tf_highlands_stream_mask(float x, float z) {
    float cx = -32.0f + 22.0f * tf_sin(z * 0.019f + 0.5f) + 7.0f * tf_cos(z * 0.053f);
    float d = fabsf(x - cx);
    float camp_protect = tf_smoothstep_asc(12.0f, 26.0f, sqrtf(x * x + z * z));
    return (1.0f - tf_smoothstep_asc(3.5f, 13.5f, d)) * camp_protect;
}

static float tf_mire_causeway_mask(float x, float z) {
    float w1 = 15.0f * tf_sin(z * 0.028f);
    float d1 = fabsf(x - w1);
    float w2 = 16.0f * tf_cos(x * 0.025f - 0.6f);
    float d2 = fabsf(z - w2);
    float d = det_min(d1, d2);
    return 1.0f - tf_smoothstep_asc(3.8f, 11.5f, d);
}

// Exact mirror of Blood `std.f32.lerp(a, b, t)` (f64 intermediate rounding)
static inline float tf_lerp(float a, float b, float t) {
    return (float)((double)a * (1.0 - (double)t) + (double)b * (double)t);
}

static inline uint32_t tf_seed_delta_u32(uint64_t world_seed) {
    if (world_seed == W10_DEFAULT_WORLD_SEED || world_seed == 0ULL) {
        return 0u;
    }
    uint32_t lo = (uint32_t)(world_seed & 0xFFFFFFFFULL);
    uint32_t hi = (uint32_t)((world_seed >> 32u) & 0xFFFFFFFFULL);
    uint32_t h = lo ^ (hi * 2246822519u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

static inline float tf_seed_ofs_f32(uint64_t world_seed, float mult) {
    uint32_t sd = tf_seed_delta_u32(world_seed);
    return sd == 0u ? 0.0f : ((float)(sd & 0x0FFFu) - 2048.0f) * mult;
}

static inline uint64_t tf_wfc_mix64(uint64_t x_in) {
    uint64_t x = x_in + 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

static inline void tf_wfc_anchor_coords(
    uint64_t world_seed,
    uint32_t *out_sx, uint32_t *out_sz,
    uint32_t *out_bx, uint32_t *out_bz,
    uint32_t *out_wx, uint32_t *out_wz
) {
    uint64_t h0 = tf_wfc_mix64(world_seed ^ 0xCA7AC00B00000001ULL);
    uint64_t h1 = tf_wfc_mix64(h0);
    uint32_t spawn_gx = 8u;
    uint32_t spawn_gz = 8u;
    int32_t boss_dx = -2;
    switch (h0 & 3ULL) {
        case 0ULL: boss_dx = 1; break;
        case 1ULL: boss_dx = -1; break;
        case 2ULL: boss_dx = 2; break;
        default:   boss_dx = -2; break;
    }
    int32_t boss_dz = -1;
    switch ((h0 >> 4u) & 3ULL) {
        case 0ULL: boss_dz = -1; break;
        case 1ULL: boss_dz = -2; break;
        case 2ULL: boss_dz = 1; break;
        default:   boss_dz = -1; break;
    }
    uint32_t boss_gx = (uint32_t)((int32_t)spawn_gx + boss_dx);
    uint32_t boss_gz = (uint32_t)((int32_t)spawn_gz + boss_dz);
    int32_t wing_dx = boss_dx > 0 ? (-2 - (int32_t)(h1 & 1ULL)) : (2 + (int32_t)(h1 & 1ULL));
    int32_t wing_dz = boss_dz < 0 ? (2 + (int32_t)((h1 >> 2u) & 1ULL)) : (-2 - (int32_t)((h1 >> 2u) & 1ULL));
    int32_t wgx = (int32_t)spawn_gx + wing_dx;
    int32_t wgz = (int32_t)spawn_gz + wing_dz;
    if (wgx < 2) wgx = 2;
    if (wgx > 13) wgx = 13;
    if (wgz < 2) wgz = 2;
    if (wgz > 13) wgz = 13;
    *out_sx = spawn_gx; *out_sz = spawn_gz;
    *out_bx = boss_gx;  *out_bz = boss_gz;
    *out_wx = (uint32_t)wgx; *out_wz = (uint32_t)wgz;
}

static inline void tf_wfc_cell_center_xz(uint32_t gx, uint32_t gz, float *out_x, float *out_z) {
    *out_x = (float)((int32_t)gx - 8) * WFC_CELL_SIZE_M;
    *out_z = (float)((int32_t)gz - 8) * WFC_CELL_SIZE_M;
}

static float tf_catacombs_seg_dist(float px, float pz, float ax, float az, float bx, float bz) {
    float vx = bx - ax;
    float vz = bz - az;
    float len2 = vx * vx + vz * vz;
    float t = len2 > 1.0e-5f ? det_clamp(((px - ax) * vx + (pz - az) * vz) / len2, 0.0f, 1.0f) : 0.0f;
    float dx = px - (ax + vx * t);
    float dz = pz - (az + vz * t);
    return sqrtf(dx * dx + dz * dz);
}

static float det_terrain_height_seeded(uint32_t biome_id, uint64_t world_seed, float x_in, float z_in) {
    if (!isfinite(x_in) || !isfinite(z_in)) return 0.0f;
    float x = det_clamp(x_in, -100000.0f, 100000.0f);
    float z = det_clamp(z_in, -100000.0f, 100000.0f);
    float r = sqrtf(x * x + z * z);
    uint32_t sd = tf_seed_delta_u32(world_seed);
    float ox = sd == 0u ? 0.0f : tf_seed_ofs_f32(world_seed, 0.045f);
    float oz = sd == 0u ? 0.0f : tf_seed_ofs_f32(world_seed ^ 0x55AA33CCULL, 0.045f);

    if (biome_id == BIOME_OBSIDIAN_CATACOMBS) {
        uint32_t sx = 0u, sz = 0u, bx = 0u, bz = 0u, wx = 0u, wz = 0u;
        tf_wfc_anchor_coords(world_seed, &sx, &sz, &bx, &bz, &wx, &wz);
        float scx = 0.0f, scz = 0.0f, bcx = 0.0f, bcz = 0.0f, wcx = 0.0f, wcz = 0.0f;
        tf_wfc_cell_center_xz(sx, sz, &scx, &scz);
        tf_wfc_cell_center_xz(bx, bz, &bcx, &bcz);
        tf_wfc_cell_center_xz(wx, wz, &wcx, &wcz);

        float ds = sqrtf((x - scx) * (x - scx) + (z - scz) * (z - scz));
        float db = sqrtf((x - bcx) * (x - bcx) + (z - bcz) * (z - bcz));
        float dw = sqrtf((x - wcx) * (x - wcx) + (z - wcz) * (z - wcz));
        float dc_sw = tf_catacombs_seg_dist(x, z, scx, scz, wcx, wcz);
        float dc_wb = tf_catacombs_seg_dist(x, z, wcx, wcz, bcx, bcz);
        float dc_sb = tf_catacombs_seg_dist(x, z, scx, scz, bcx, bcz);

        float room_spawn = 1.0f - tf_smoothstep_asc(14.0f, 23.0f, ds);
        float room_boss = 1.0f - tf_smoothstep_asc(16.0f, 25.0f, db);
        float room_wing = 1.0f - tf_smoothstep_asc(12.0f, 21.0f, dw);
        float path_k = 1.0f - tf_smoothstep_asc(7.5f, 14.5f, det_min(dc_sw, det_min(dc_wb, dc_sb)));
        float open_k = det_clamp(det_max(det_max(room_spawn, room_boss), det_max(room_wing, path_k)), 0.0f, 1.0f);

        float pool_n = tf_fbm4(x * 0.055f + ox, z * 0.055f + oz, 2089u ^ sd);
        float moat_ring = 1.0f - tf_smoothstep_asc(2.5f, 7.5f, fabsf(ds - (17.5f + pool_n * 5.5f)));
        float moat = moat_ring * tf_smoothstep_asc(-0.20f, 0.35f, -pool_n);
        float carved_floor = 0.25f + tf_fbm4(x * 0.04f + ox, z * 0.04f + oz, 2003u ^ sd) * 0.24f - moat * 0.85f;
        float basalt_wall = 9.5f + tf_ridged3(x * 0.015f + ox * 0.2f, z * 0.015f + oz * 0.2f, 2333u ^ sd) * 14.0f;
        float outer_k = tf_smoothstep_asc(180.0f, 265.0f, r);
        float h_cat = tf_lerp(basalt_wall, carved_floor, open_k);
        float camp_k = 1.0f - tf_smoothstep_asc(5.5f, 10.5f, r);
        float h_camp = tf_lerp(h_cat, 0.30f, camp_k);
        return h_camp + outer_k * 18.0f;
    }

    if (biome_id == BIOME_SUNKEN_MIRE) {
        float macro_h = tf_fbm4(x * 0.0115f + ox, z * 0.0115f + oz, 701u ^ sd) * 3.10f;
        float hummock = tf_fbm4(x * 0.036f + 4.2f + ox, z * 0.036f - 2.7f + oz, 919u ^ sd) * 1.15f;
        float micro = tf_value_noise_2d(x * 0.14f, z * 0.14f, 1201u ^ sd) * 0.14f;
        float base_h = 0.05f + macro_h + hummock + micro;

        float causeway = tf_mire_causeway_mask(x + ox * 4.0f, z + oz * 4.0f);
        float h_walk = base_h + causeway * (0.95f - det_min(base_h, 0.95f)) * 0.72f;

        float spawn_k = 1.0f - tf_smoothstep_asc(8.0f, 22.0f, r);
        float h_spawn = tf_lerp(h_walk, 0.92f + micro * 0.45f, spawn_k);

        float rim_k = tf_smoothstep_asc(196.0f, 280.0f, r);
        float rim_h = rim_k * (16.5f + tf_ridged3(x * 0.0085f, z * 0.0085f, 1453u ^ sd) * 18.0f);
        return h_spawn + rim_h;
    }

    float hills = tf_fbm4(x * 0.0095f + ox, z * 0.0095f + oz, 103u ^ sd) * 6.80f;
    float ridges = tf_ridged3(x * 0.017f + 2.1f + ox, z * 0.017f - 3.4f + oz, 311u ^ sd) * 3.40f;
    float detail = tf_fbm4(x * 0.052f, z * 0.052f, 521u ^ sd) * 0.65f;
    float valley_bowl = tf_smoothstep_asc(20.0f, 210.0f, r) * 3.20f;
    float h0 = 1.65f + hills + ridges + detail + valley_bowl;

    float trail = tf_highlands_trail_mask(x + ox * 5.0f, z + oz * 5.0f);
    float h_trail = tf_lerp(h0, 1.85f + hills * 0.48f + detail * 0.25f, trail * 0.62f);

    float stream = tf_highlands_stream_mask(x + ox * 6.0f, z + oz * 6.0f);
    float h_stream = tf_lerp(h_trail, -2.15f + detail * 0.18f, stream * 0.88f);

    float camp_k = 1.0f - tf_smoothstep_asc(10.0f, 26.0f, r);
    float h_camp = tf_lerp(h_stream, 1.55f + detail * 0.18f, camp_k);

    float outer_k = tf_smoothstep_asc(192.0f, 284.0f, r);
    float outer_h = outer_k * (22.0f + tf_ridged3(x * 0.0075f, z * 0.0075f, 643u ^ sd) * 24.0f);
    return h_camp + outer_h;
}

static DetVec3 det_terrain_normal_seeded(uint32_t biome_id, uint64_t world_seed, float x_in, float z_in) {
    if (!isfinite(x_in) || !isfinite(z_in)) return v3_new(0.0f, 1.0f, 0.0f);
    float x = det_clamp(x_in, -100000.0f, 100000.0f);
    float z = det_clamp(z_in, -100000.0f, 100000.0f);
    const float eps = 0.15f;
    float hx0 = det_terrain_height_seeded(biome_id, world_seed, x - eps, z);
    float hx1 = det_terrain_height_seeded(biome_id, world_seed, x + eps, z);
    float hz0 = det_terrain_height_seeded(biome_id, world_seed, x, z - eps);
    float hz1 = det_terrain_height_seeded(biome_id, world_seed, x, z + eps);
    float dx = (hx1 - hx0) / (2.0f * eps);
    float dz = (hz1 - hz0) / (2.0f * eps);
    DetVec3 n = v3_norm_or_zero(v3_new(-dx, 1.0f, -dz));
    if (n.y <= 0.0f || !v3_is_finite(n)) return v3_new(0.0f, 1.0f, 0.0f);
    return n;
}

// ============================================================================
// Wave 9 Procedural Enemy Pose + Hero Frame Selection + Rolling-Terrain IK
// ============================================================================

static inline uint32_t det_best_frame_for_action_time(
    const uint32_t *tag_start,
    const uint32_t *tag_count,
    uint32_t action_tag,
    uint32_t weapon_kind,
    float speed_mps,
    float action_time,
    float stride_phase
) {
    uint32_t tag = action_tag < MM_ACTION_TAG_COUNT ? action_tag : 0u;
    if (tag == ACTION_TAG_LOCOMOTION) {
        float ph = isfinite(stride_phase) ? (stride_phase - floorf(stride_phase)) : 0.0f;
        if (speed_mps < 0.35f) {
            return ((uint32_t)(ph * 8.0f)) % 8u;
        } else if (speed_mps < 3.9f) {
            return 8u + (((uint32_t)(ph * 10.0f)) % 10u);
        } else if (speed_mps < 6.6f) {
            return 18u + (((uint32_t)(ph * 10.0f)) % 10u);
        } else {
            return 28u + (((uint32_t)(ph * 10.0f)) % 10u);
        }
    }
    uint32_t start = tag_start[tag];
    uint32_t cnt = tag_count[tag];
    if (tag >= ACTION_TAG_COMBO_1 && tag <= ACTION_TAG_HEAVY_RMB) {
        uint32_t wk = weapon_kind & 3u;
        uint32_t w_start = start + wk * 7u;
        uint32_t idx = (uint32_t)(det_clamp(action_time, 0.0f, 0.999f) * 7.0f);
        if (idx > 6u) idx = 6u;
        return w_start + idx;
    }
    if (cnt == 0u) return 0u;
    uint32_t idx = (uint32_t)(det_clamp(action_time, 0.0f, 0.999f) * (float)cnt);
    if (idx >= cnt) idx = cnt - 1u;
    return start + idx;
}

static inline void det_copy_hero_frame_pose(
    const float *hero_db_poses,
    uint32_t hero_frame_count,
    uint32_t frame_idx,
    DetSkeletonPose *out_pose
) {
    uint32_t clamped = frame_idx < hero_frame_count ? frame_idx : (hero_frame_count - 1u);
    size_t base = (size_t)clamped * ANIM_MAX_JOINTS * 7u;
    out_pose->joint_count = W9_HERO_JOINT_COUNT;
    for (uint32_t j = 0u; j < W9_HERO_JOINT_COUNT; j++) {
        size_t o = base + (size_t)j * 7u;
        out_pose->local[j].trans = v3_new(hero_db_poses[o + 0u], hero_db_poses[o + 1u], hero_db_poses[o + 2u]);
        DetQuat r = { hero_db_poses[o + 3u], hero_db_poses[o + 4u], hero_db_poses[o + 5u], hero_db_poses[o + 6u] };
        out_pose->local[j].rot = r;
    }
}

// Exact mirror of `pora_anim.eval_enemy_procedural_pose` (`packages/pora_anim/batch.blood`)
static void det_eval_enemy_procedural_pose(
    const DetSkeleton *sk,
    PoraW9ActorAnimInput inp,
    DetSkeletonPose *pose
) {
    det_pose_reset_to_bind(pose, sk);
    uint32_t arch = inp.archetype;
    float speed = det_clamp(inp.speed_mps, 0.0f, 12.0f);
    float loco = det_clamp(speed / 4.5f, 0.0f, 1.0f);
    float t = inp.action_time;
    float ph = inp.stride_phase * DET_TAU;
    float s_ph = 0.0f, c_ph = 1.0f;
    float s_2ph = 0.0f, c_2ph = 1.0f;
    float s_br = 0.0f, c_br = 1.0f;
    det_sin_cos(ph, &s_ph, &c_ph);
    det_sin_cos(ph * 2.0f, &s_2ph, &c_2ph);
    det_sin_cos(t * 2.6f, &s_br, &c_br);

    float bob_amp = arch == ANIM_ARCH_BRIMSTONE_COLOSSUS ? 0.10f : (arch == ANIM_ARCH_MIRE_WRAITH ? 0.07f : 0.055f);
    float stride_amp = arch == ANIM_ARCH_ASH_STALKER ? 0.62f : (arch == ANIM_ARCH_BRIMSTONE_COLOSSUS ? 0.36f : 0.48f);
    float arm_amp = arch == ANIM_ARCH_MIRE_WRAITH ? 0.25f : 0.44f;
    float lean_fwd = arch == ANIM_ARCH_ASH_STALKER ? 0.28f : (arch == ANIM_ARCH_BRIMSTONE_COLOSSUS ? 0.12f : 0.14f);

    pose->local[W9_EJOINT_PELVIS].trans.y = sk->joints[0].rest_local_pos.y + bob_amp * loco * s_2ph + 0.015f * s_br;
    pose->local[W9_EJOINT_PELVIS].rot = q_from_euler_xyz(lean_fwd * loco, 0.08f * loco * s_ph, 0.04f * loco * c_ph);
    pose->local[W9_EJOINT_SPINE].rot = q_from_euler_xyz(0.08f * s_br + lean_fwd * 0.5f * loco, -0.14f * loco * s_ph, 0.0f);
    pose->local[W9_EJOINT_HEAD].rot = q_from_euler_xyz(-0.08f * loco + 0.04f * s_br, 0.06f * s_ph, 0.0f);
    pose->local[W9_EJOINT_JAW_TAIL].rot = q_from_euler_xyz(-0.18f * det_max(0.0f, s_br), 0.0f, 0.0f);

    pose->local[W9_EJOINT_L_THIGH].rot = q_from_euler_xyz(stride_amp * loco * s_ph, 0.0f, 0.0f);
    pose->local[W9_EJOINT_L_SHIN].rot = q_from_euler_xyz(-det_max(0.0f, -s_ph) * 0.55f * loco, 0.0f, 0.0f);
    pose->local[W9_EJOINT_R_THIGH].rot = q_from_euler_xyz(-stride_amp * loco * s_ph, 0.0f, 0.0f);
    pose->local[W9_EJOINT_R_SHIN].rot = q_from_euler_xyz(-det_max(0.0f, s_ph) * 0.55f * loco, 0.0f, 0.0f);

    pose->local[W9_EJOINT_L_UPPER_ARM].rot = q_from_euler_xyz(-arm_amp * loco * s_ph + 0.14f, 0.0f, -0.12f);
    pose->local[W9_EJOINT_L_FOREARM].rot = q_from_euler_xyz(0.35f + 0.15f * loco, 0.0f, 0.0f);
    pose->local[W9_EJOINT_R_UPPER_ARM].rot = q_from_euler_xyz(arm_amp * loco * s_ph + 0.14f, 0.0f, 0.12f);
    pose->local[W9_EJOINT_R_FOREARM].rot = q_from_euler_xyz(0.35f + 0.15f * loco, 0.0f, 0.0f);

    uint32_t tag = inp.action_tag;
    if (tag == ACTION_TAG_COMBO_1 || tag == ACTION_TAG_COMBO_2 || tag == ACTION_TAG_COMBO_3 || tag == ACTION_TAG_HEAVY_RMB) {
        float u = det_clamp(t, 0.0f, 1.0f);
        float sw = 0.0f, cw = 1.0f;
        det_sin_cos(u * DET_PI, &sw, &cw);
        float slam = u < 0.45f ? (u / 0.45f)
            : (u < 0.70f ? (1.0f - ((u - 0.45f) / 0.25f) * 1.85f)
                         : (-0.85f + ((u - 0.70f) / 0.30f) * 0.85f));
        pose->local[W9_EJOINT_SPINE].rot = q_from_euler_xyz(-0.32f * slam, 0.18f * sw, 0.0f);
        pose->local[W9_EJOINT_L_UPPER_ARM].rot = q_from_euler_xyz(1.35f * slam, 0.0f, -0.25f);
        pose->local[W9_EJOINT_R_UPPER_ARM].rot = q_from_euler_xyz(1.35f * slam, 0.0f, 0.25f);
        pose->local[W9_EJOINT_JAW_TAIL].rot = q_from_euler_xyz(-0.55f * det_max(0.0f, sw), 0.0f, 0.0f);
    } else if (tag == ACTION_TAG_HIT_FLINCH) {
        float fl = 0.0f, cf = 1.0f;
        det_sin_cos(det_clamp(t, 0.0f, 1.0f) * DET_PI, &fl, &cf);
        pose->local[W9_EJOINT_SPINE].rot = q_from_euler_xyz(-0.38f * fl, 0.22f * fl, 0.10f * fl);
        pose->local[W9_EJOINT_HEAD].rot = q_from_euler_xyz(-0.28f * fl, -0.18f * fl, 0.0f);
    } else if (tag == ACTION_TAG_DEATH) {
        float d = det_clamp(t, 0.0f, 1.0f);
        float fall = d * d;
        pose->local[W9_EJOINT_PELVIS].trans.y = det_lerp(sk->joints[0].rest_local_pos.y, 0.24f, fall);
        pose->local[W9_EJOINT_PELVIS].rot = q_from_euler_xyz(-1.42f * fall, 0.0f, 0.15f * fall);
    }
}

static void det_eval_fk_dq(const DetSkeleton *sk, DetSkeletonPose *pose) {
    uint32_t n = sk->joint_count < ANIM_MAX_JOINTS ? sk->joint_count : ANIM_MAX_JOINTS;
    pose->joint_count = n;
    for (uint32_t i = 0u; i < n; i++) {
        DetJointPose lp = pose->local[i];
        DetDualQuat local_dq = dq_from_rot_trans(lp.rot, lp.trans);
        int32_t p = sk->joints[i].parent;
        DetDualQuat model = (p >= 0 && (uint32_t)p < i)
            ? dq_mul(pose->model_dq[p], local_dq)
            : local_dq;
        DetDualQuat skin = dq_mul(model, sk->inv_bind_dq[i]);
        pose->model_dq[i] = model;
        pose->skin_dq[i] = skin;
        pose->skin_mats[i] = dq_to_bone_mat(skin);
    }
}

static inline float det_wrap_angle_pi(float a_in) {
    if (!isfinite(a_in)) return 0.0f;
    float a = a_in;
    if (fabsf(a) > 1000.0f) {
        a = remainderf(a, DET_TAU);
    }
    while (a > DET_PI) a = a - DET_TAU;
    while (a < -DET_PI) a = a + DET_TAU;
    return a;
}

static inline void det_foot_lock_weights(float speed_mps, float stride_phase, float *out_lw, float *out_rw) {
    if (speed_mps < 0.25f) {
        *out_lw = 1.0f;
        *out_rw = 1.0f;
        return;
    }
    float ph = isfinite(stride_phase) ? (stride_phase - floorf(stride_phase)) : 0.0f;
    float s = 0.0f, c = 1.0f;
    det_sin_cos(ph * DET_TAU, &s, &c);
    float move_k = det_clamp((speed_mps - 0.25f) / 1.5f, 0.0f, 1.0f);
    *out_lw = det_lerp(1.0f, s <= 0.15f ? 1.0f : 0.35f, move_k);
    *out_rw = det_lerp(1.0f, s >= -0.15f ? 1.0f : 0.35f, move_k);
}

static inline void det_local_to_world_xz(DetVec3 local_p, float world_x, float world_z, float world_yaw, float *out_wx, float *out_wz) {
    float s = 0.0f, c = 1.0f;
    det_sin_cos(world_yaw, &s, &c);
    *out_wx = local_p.x * c + local_p.z * s + world_x;
    *out_wz = -local_p.x * s + local_p.z * c + world_z;
}

static inline DetVec3 det_world_dir_to_local(DetVec3 world_dir, float world_yaw) {
    float s = 0.0f, c = 1.0f;
    det_sin_cos(world_yaw, &s, &c);
    return v3_norm_or_zero(v3_new(
        world_dir.x * c - world_dir.z * s,
        world_dir.y,
        world_dir.x * s + world_dir.z * c
    ));
}

// Exact mirror of `pora_anim.solve_two_bone_ik` (`packages/pora_anim/ik.blood`)
static inline void det_solve_two_bone_ik_dirs(
    DetVec3 hip,
    DetVec3 target,
    DetVec3 pole,
    float len_upper_in,
    float len_lower_in,
    float soft_margin_in,
    DetVec3 *out_upper_dir,
    DetVec3 *out_lower_dir
) {
    float l1 = isfinite(len_upper_in) ? det_max(len_upper_in, 1.0e-3f) : 0.4f;
    float l2 = isfinite(len_lower_in) ? det_max(len_lower_in, 1.0e-3f) : 0.4f;
    DetVec3 safe_hip = v3_is_finite(hip) ? hip : v3_new(0.0f, 0.0f, 0.0f);
    DetVec3 safe_tgt = v3_is_finite(target) ? target : v3_add(safe_hip, v3_new(0.0f, -(l1 + l2) * 0.85f, 0.0f));
    DetVec3 safe_pole = v3_is_finite(pole) ? pole : v3_add(safe_hip, v3_new(0.0f, 0.0f, -1.0f));

    DetVec3 to_target = v3_sub(safe_tgt, safe_hip);
    float raw_dist = v3_len(to_target);
    DetVec3 dir = raw_dist > 1.0e-6f ? v3_scale(to_target, 1.0f / raw_dist) : v3_new(0.0f, -1.0f, 0.0f);

    float max_sum = l1 + l2;
    float d_max_hard = max_sum * 0.9992f;
    float d_min = det_min(
        d_max_hard * 0.98f,
        det_max(fabsf(l1 - l2) + 1.0e-3f, max_sum * 0.06f)
    );
    float margin = isfinite(soft_margin_in) ? det_clamp(soft_margin_in, 0.0f, 0.15f) : 0.02f;
    float d_soft = det_max(d_min, d_max_hard * (1.0f - margin));

    float dist = raw_dist;
    if (raw_dist > d_soft) {
        float span = det_max(d_max_hard - d_soft, 1.0e-5f);
        float excess = raw_dist - d_soft;
        dist = d_soft + span * (1.0f - 1.0f / (1.0f + excess / span));
        if (dist > d_max_hard) dist = d_max_hard;
    } else if (raw_dist < d_min) {
        dist = d_min;
    }

    DetVec3 end_pos = v3_add(safe_hip, v3_scale(dir, dist));

    float cos_hip = det_clamp((l1 * l1 + dist * dist - l2 * l2) / (2.0f * l1 * dist), -1.0f, 1.0f);
    float sin_hip = sqrtf(det_max(0.0f, 1.0f - cos_hip * cos_hip));

    DetVec3 pole_rel = v3_sub(safe_pole, safe_hip);
    DetVec3 bend_raw = v3_sub(pole_rel, v3_scale(dir, v3_dot(pole_rel, dir)));
    DetVec3 bend_dir;
    if (v3_len_sq(bend_raw) > 1.0e-8f) {
        bend_dir = v3_norm_or_zero(bend_raw);
    } else {
        DetVec3 pref = fabsf(dir.z) < 0.9f ? v3_new(0.0f, 0.0f, -1.0f) : v3_new(1.0f, 0.0f, 0.0f);
        DetVec3 fb = v3_sub(pref, v3_scale(dir, v3_dot(pref, dir)));
        bend_dir = v3_norm_or_zero(fb);
    }

    DetVec3 knee_pos = v3_add(v3_add(safe_hip, v3_scale(dir, l1 * cos_hip)), v3_scale(bend_dir, l1 * sin_hip));
    *out_upper_dir = v3_norm_or_zero(v3_sub(knee_pos, safe_hip));
    *out_lower_dir = v3_norm_or_zero(v3_sub(end_pos, knee_pos));
}

static inline void det_align_chain_bone(
    DetQuat parent_rot,
    DetQuat cur_model_rot,
    DetVec3 bind_local_dir,
    DetVec3 target_model_dir,
    DetQuat *out_local,
    DetQuat *out_model
) {
    DetVec3 cur_dir = q_rot_v3(cur_model_rot, bind_local_dir);
    DetQuat delta = q_from_to(cur_dir, target_model_dir);
    DetQuat new_model = q_norm(q_mul(delta, cur_model_rot));
    DetQuat new_local = q_norm(q_mul(q_conj(parent_rot), new_model));
    *out_local = new_local;
    *out_model = new_model;
}

static void det_apply_leg_ik_normal(
    const DetSkeleton *sk,
    DetSkeletonPose *pose,
    uint32_t hip_idx,
    uint32_t knee_idx,
    int32_t foot_idx,
    DetVec3 shin_tip_local,
    DetVec3 target_end,
    DetVec3 terrain_normal_local,
    float pole_x_sign,
    float lock_weight,
    float soft_margin
) {
    DetQuat pelvis_rot = pose->model_dq[W9_JOINT_PELVIS].real;
    DetVec3 hip_pos = dq_translation(pose->model_dq[hip_idx]);
    DetVec3 pole = v3_add(hip_pos, v3_new(pole_x_sign * 0.08f, -0.05f, sk->knee_pole_z * 0.68f));
    DetVec3 upper_dir = v3_new(0.0f, -1.0f, 0.0f);
    DetVec3 lower_dir = v3_new(0.0f, -1.0f, 0.0f);
    det_solve_two_bone_ik_dirs(hip_pos, target_end, pole, sk->thigh_len, sk->shin_len, soft_margin, &upper_dir, &lower_dir);

    DetQuat new_hip_local, new_hip_model;
    det_align_chain_bone(
        pelvis_rot,
        pose->model_dq[hip_idx].real,
        v3_norm_or_zero(sk->joints[knee_idx].rest_local_pos),
        upper_dir,
        &new_hip_local,
        &new_hip_model
    );
    pose->local[hip_idx].rot = new_hip_local;

    DetVec3 bind_lower_local = foot_idx >= 0
        ? v3_norm_or_zero(sk->joints[foot_idx].rest_local_pos)
        : v3_norm_or_zero(shin_tip_local);
    DetQuat cur_knee_model = q_norm(q_mul(new_hip_model, pose->local[knee_idx].rot));
    DetQuat new_knee_local, new_knee_model;
    det_align_chain_bone(
        new_hip_model,
        cur_knee_model,
        bind_lower_local,
        lower_dir,
        &new_knee_local,
        &new_knee_model
    );
    pose->local[knee_idx].rot = new_knee_local;

    if (foot_idx >= 0) {
        DetQuat ground_align_model = q_from_to(v3_new(0.0f, 1.0f, 0.0f), terrain_normal_local);
        DetQuat target_local = q_norm(q_mul(q_conj(new_knee_model), ground_align_model));
        pose->local[foot_idx].rot = q_nlerp(pose->local[foot_idx].rot, target_local, det_clamp(lock_weight, 0.0f, 1.0f));
    }
}

static inline DetVec3 det_current_foot_model_pos(const DetSkeleton *sk, const DetSkeletonPose *pose, int is_left) {
    if (is_left) {
        if (sk->l_foot_joint >= 0) {
            return dq_translation(pose->model_dq[sk->l_foot_joint]);
        }
        return dq_transform_point(pose->model_dq[sk->l_shin_joint], sk->l_shin_tip_local);
    }
    if (sk->r_foot_joint >= 0) {
        return dq_translation(pose->model_dq[sk->r_foot_joint]);
    }
    return dq_transform_point(pose->model_dq[sk->r_shin_joint], sk->r_shin_tip_local);
}

// Exact mirror of `pora_anim.solve_terrain_foot_ik_seeded` (`packages/pora_anim/terrain_ik.blood`)
static void det_solve_terrain_foot_ik_seeded(
    const DetSkeleton *sk,
    DetSkeletonPose *pose,
    uint32_t biome_id,
    uint64_t world_seed,
    float world_x,
    float world_z,
    float yaw,
    float aim_yaw,
    float speed,
    float stride_phase
) {
    float world_y = det_terrain_height_seeded(biome_id, world_seed, world_x, world_z);

    // 1. Upper-body twist toward cursor `aim_yaw` (clamped ±0.95 rad)
    float aim_delta = det_clamp(det_wrap_angle_pi(aim_yaw - yaw), -0.95f, 0.95f);
    if (fabsf(aim_delta) > 1.0e-4f) {
        DetQuat q_lo = q_from_euler_xyz(0.0f, aim_delta * 0.30f, 0.0f);
        DetQuat q_hi = q_from_euler_xyz(0.0f, aim_delta * 0.42f, 0.0f);
        DetQuat q_hd = q_from_euler_xyz(0.0f, aim_delta * 0.28f, 0.0f);
        uint32_t lo_i = sk->spine_lower_joint;
        uint32_t hi_i = sk->spine_upper_joint;
        uint32_t hd_i = sk->head_joint;
        pose->local[lo_i].rot = q_norm(q_mul(q_lo, pose->local[lo_i].rot));
        if (hi_i != lo_i) {
            pose->local[hi_i].rot = q_norm(q_mul(q_hi, pose->local[hi_i].rot));
        }
        pose->local[hd_i].rot = q_norm(q_mul(q_hd, pose->local[hd_i].rot));
    }

    // 2. Initial FK for exact world foot XZ coordinates
    det_eval_fk_dq(sk, pose);
    DetVec3 l_fk = det_current_foot_model_pos(sk, pose, 1);
    DetVec3 r_fk = det_current_foot_model_pos(sk, pose, 0);

    float lwx = 0.0f, lwz = 0.0f, rwx = 0.0f, rwz = 0.0f;
    det_local_to_world_xz(l_fk, world_x, world_z, yaw, &lwx, &lwz);
    det_local_to_world_xz(r_fk, world_x, world_z, yaw, &rwx, &rwz);

    float h_l = det_terrain_height_seeded(biome_id, world_seed, lwx, lwz);
    float h_r = det_terrain_height_seeded(biome_id, world_seed, rwx, rwz);
    DetVec3 n_l_world = det_terrain_normal_seeded(biome_id, world_seed, lwx, lwz);
    DetVec3 n_r_world = det_terrain_normal_seeded(biome_id, world_seed, rwx, rwz);
    DetVec3 n_l_local = det_world_dir_to_local(n_l_world, yaw);
    DetVec3 n_r_local = det_world_dir_to_local(n_r_world, yaw);

    float lw = 1.0f, rw = 1.0f;
    det_foot_lock_weights(speed, stride_phase, &lw, &rw);

    float l_planted_y = (h_l - world_y) + sk->foot_sole_offset_y;
    float r_planted_y = (h_r - world_y) + sk->foot_sole_offset_y;

    float l_target_y = det_max(l_planted_y, det_lerp(l_fk.y, l_planted_y, lw));
    float r_target_y = det_max(r_planted_y, det_lerp(r_fk.y, r_planted_y, rw));
    DetVec3 l_target = v3_new(l_fk.x, l_target_y, l_fk.z);
    DetVec3 r_target = v3_new(r_fk.x, r_target_y, r_fk.z);

    // 3. Slope pelvis drop + extra over-reach safety drop
    float slope_drop = det_min(0.0f, det_min(h_l, h_r) - world_y);
    float max_drop = -(sk->thigh_len + sk->shin_len) * 0.48f;
    float pelvis_drop = det_max(slope_drop, max_drop);
    if (pelvis_drop < -1.0e-5f) {
        pose->local[W9_JOINT_PELVIS].trans.y = pose->local[W9_JOINT_PELVIS].trans.y + pelvis_drop;
        det_eval_fk_dq(sk, pose);
    }

    float max_reach = (sk->thigh_len + sk->shin_len) * 0.97f;
    DetVec3 l_hip = dq_translation(pose->model_dq[sk->l_thigh_joint]);
    DetVec3 r_hip = dq_translation(pose->model_dq[sk->r_thigh_joint]);
    float over = det_max(v3_dist(l_hip, l_target) - max_reach, v3_dist(r_hip, r_target) - max_reach);
    if (over > 1.0e-4f) {
        float extra = -det_min(over, sk->thigh_len * 0.55f);
        pose->local[W9_JOINT_PELVIS].trans.y = pose->local[W9_JOINT_PELVIS].trans.y + extra;
        det_eval_fk_dq(sk, pose);
    }

    // 4. Exact 2-bone analytical leg IK with tight soft margin (0.002 m)
    det_apply_leg_ik_normal(
        sk, pose,
        sk->l_thigh_joint, sk->l_shin_joint, sk->l_foot_joint, sk->l_shin_tip_local,
        l_target, n_l_local, -1.0f, lw, 0.002f
    );
    det_apply_leg_ik_normal(
        sk, pose,
        sk->r_thigh_joint, sk->r_shin_joint, sk->r_foot_joint, sk->r_shin_tip_local,
        r_target, n_r_local, 1.0f, rw, 0.002f
    );

    // 5. Final FK pass producing consistent `model_dq`, `skin_dq`, and `skin_mats`
    det_eval_fk_dq(sk, pose);
}

typedef struct {
    const PoraW9ActorAnimInput *inputs;
    const float *hero_db_poses;
    uint32_t hero_frame_count;
    const uint32_t *hero_tag_start;
    const uint32_t *hero_tag_count;
    int has_hero_db;
    uint64_t world_seed;
    PoraBoneMatGpu *out_bones;
    size_t out_bone_cap;
    DetSkeleton skels[W9_ARCHETYPE_COUNT];
} EvalActorPosesCtx;

static void kernel_eval_actor_poses_and_ik(uint32_t start, uint32_t end, uint32_t worker_id, void *raw_ctx) {
    (void)worker_id;
    const EvalActorPosesCtx *ctx = (const EvalActorPosesCtx *)raw_ctx;
    const PoraW9ActorAnimInput *inputs = ctx->inputs;
    PoraBoneMatGpu *out_bones = ctx->out_bones;
    const size_t cap = ctx->out_bone_cap;

    DetSkeletonPose pose_buf;

    for (uint32_t i = start; i < end; i++) {
        const PoraW9ActorAnimInput inp = inputs[i];
        uint32_t s_idx = inp.archetype <= ANIM_ARCH_MIRE_WRAITH ? inp.archetype : 0u;
        const DetSkeleton *sk = &ctx->skels[s_idx];
        uint32_t jc = sk->joint_count;
        size_t base = (size_t)inp.bone_offset;
        if (inp.bone_offset == ANIM_BONE_OFFSET_NONE || base > cap || (size_t)jc > (cap - base)) {
            continue;
        }

        if (inp.archetype == ANIM_ARCH_HERO) {
            if (!ctx->has_hero_db) continue;
            uint32_t f_idx = det_best_frame_for_action_time(
                ctx->hero_tag_start,
                ctx->hero_tag_count,
                inp.action_tag,
                inp.weapon_kind,
                inp.speed_mps,
                inp.action_time,
                inp.stride_phase
            );
            det_copy_hero_frame_pose(ctx->hero_db_poses, ctx->hero_frame_count, f_idx, &pose_buf);
        } else {
            det_eval_enemy_procedural_pose(sk, inp, &pose_buf);
        }

        int enable_ik = (inp.flags & ANIM_FLAG_FOOT_IK) != 0u;
        int norm_mesh = (inp.flags & ANIM_FLAG_NORMALIZED_MESH) != 0u;
        if (enable_ik) {
            det_solve_terrain_foot_ik_seeded(
                sk,
                &pose_buf,
                inp.biome_id,
                ctx->world_seed,
                inp.world_x,
                inp.world_z,
                inp.world_yaw,
                inp.aim_yaw,
                inp.speed_mps,
                inp.stride_phase
            );
        } else {
            det_eval_fk_dq(sk, &pose_buf);
        }

        for (uint32_t j = 0u; j < jc; j++) {
            PoraBoneMatGpu m = pose_buf.skin_mats[j];
            out_bones[base + (size_t)j] = norm_mesh
                ? bm_to_norm_mesh_space(m, sk->mesh_scale, sk->mesh_center_offset)
                : m;
        }
    }
}

uint32_t pora_jobs_parallel_eval_actor_poses_and_ik_seeded(
    uint64_t pool_handle,
    const PoraW9ActorAnimInput *inputs,
    size_t input_count,
    const float *hero_db_poses,
    size_t hero_db_poses_len,
    const uint32_t *hero_tag_start,
    size_t hero_tag_start_len,
    const uint32_t *hero_tag_count,
    size_t hero_tag_count_len,
    uint64_t world_seed,
    PoraBoneMatGpu *out_bones,
    size_t out_bone_count,
    uint32_t grain_size,
    PoraJobDispatchStats *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (pool_handle == 0u || !inputs || !out_bones || input_count == 0u || out_bone_count == 0u || input_count > 0xFFFFFFFFu) {
        return 0u;
    }

    uint32_t hero_frame_count = (uint32_t)(hero_db_poses_len / (ANIM_MAX_JOINTS * 7u));
    int has_hero_db = (hero_db_poses != NULL && hero_tag_start != NULL && hero_tag_count != NULL
        && hero_frame_count > 0u && hero_tag_start_len >= MM_ACTION_TAG_COUNT && hero_tag_count_len >= MM_ACTION_TAG_COUNT);

    EvalActorPosesCtx ctx;
    ctx.inputs = inputs;
    ctx.hero_db_poses = hero_db_poses;
    ctx.hero_frame_count = hero_frame_count;
    ctx.hero_tag_start = hero_tag_start;
    ctx.hero_tag_count = hero_tag_count;
    ctx.has_hero_db = has_hero_db;
    ctx.world_seed = world_seed;
    ctx.out_bones = out_bones;
    ctx.out_bone_cap = out_bone_count;
    det_build_all_skeletons(ctx.skels);

    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;
    pora_sync_lock(&pool->dispatch_lock);

    uint32_t processed = pora_jobs_parallel_for_locked(
        pool,
        (uint32_t)input_count,
        grain_size == 0u ? 32u : grain_size,
        kernel_eval_actor_poses_and_ik,
        &ctx
    );

    // Deterministic order-independent FNV-1a bitwise checksum in exact actor order
    uint64_t h64 = 0xCBF29CE484222325ULL;
    uint32_t evaluated = 0u;
    for (uint32_t i = 0u; i < processed; i++) {
        const PoraW9ActorAnimInput inp = inputs[i];
        uint32_t jc = inp.archetype == ANIM_ARCH_HERO ? W9_HERO_JOINT_COUNT : W9_ENEMY_JOINT_COUNT;
        size_t base = (size_t)inp.bone_offset;
        if (inp.bone_offset == ANIM_BONE_OFFSET_NONE || base > out_bone_count || (size_t)jc > (out_bone_count - base)) {
            continue;
        }
        if (inp.archetype == ANIM_ARCH_HERO && !has_hero_db) {
            continue;
        }
        evaluated += 1u;
        for (uint32_t j = 0u; j < jc; j++) {
            const PoraBoneMatGpu *m = &out_bones[base + (size_t)j];
            for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(m->row0[k]));
            for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(m->row1[k]));
            for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(m->row2[k]));
        }
    }

    pool->last_stats.output_fnv64 = h64;
    if (out_stats) *out_stats = pool->last_stats;
    pora_sync_unlock(&pool->dispatch_lock);
    return evaluated;
}

uint32_t pora_jobs_parallel_eval_actor_poses_and_ik(
    uint64_t pool_handle,
    const PoraW9ActorAnimInput *inputs,
    size_t input_count,
    const float *hero_db_poses,
    size_t hero_db_poses_len,
    const uint32_t *hero_tag_start,
    size_t hero_tag_start_len,
    const uint32_t *hero_tag_count,
    size_t hero_tag_count_len,
    PoraBoneMatGpu *out_bones,
    size_t out_bone_count,
    uint32_t grain_size,
    PoraJobDispatchStats *out_stats
) {
    return pora_jobs_parallel_eval_actor_poses_and_ik_seeded(
        pool_handle, inputs, input_count,
        hero_db_poses, hero_db_poses_len,
        hero_tag_start, hero_tag_start_len,
        hero_tag_count, hero_tag_count_len,
        W10_DEFAULT_WORLD_SEED,
        out_bones, out_bone_count,
        grain_size, out_stats
    );
}

// ============================================================================
// Wave 8 Production Kernel #2: Parallel Scene Instance + Prev + SDF Extraction
// (2-Phase Lock-Free Chunk Prefix-Sum Compaction — 100% Bit-Identical to `pora_scene`!)
// ============================================================================

#define CULL_FLAG_EMIT_SDF    1u
#define CULL_FLAG_SKINNED     2u
#define CULL_FLAG_ALWAYS_VIS  4u
#define VIS_FLAG_VISIBLE      1u
#define VIS_FLAG_EMIT_SDF     2u

static inline uint32_t eval_actor_cull_flags(const PoraActorCullInput *inp, const PoraSceneCullParams *p) {
    float dx = inp->pos_x - p->cam_x;
    float dy = inp->pos_y - p->cam_y;
    float dz = inp->pos_z - p->cam_z;
    float d2 = dx * dx + dy * dy + dz * dz;
    float dist = sqrtf(d2 + 1.0e-6f);

    int visible = 1;
    if ((inp->flags & CULL_FLAG_ALWAYS_VIS) == 0u) {
        if (dist > p->max_dist + inp->bound_radius) {
            visible = 0;
        } else if (dist > inp->bound_radius * 2.0f) {
            float dot = (dx * p->fwd_x + dy * p->fwd_y + dz * p->fwd_z) / dist;
            if (dot < p->cos_half_fov) visible = 0;
        }
    }

    int emit_sdf = visible
        && ((inp->flags & CULL_FLAG_EMIT_SDF) != 0u)
        && (dist <= p->sdf_max_dist + inp->bound_radius);

    return (visible ? VIS_FLAG_VISIBLE : 0u) | (emit_sdf ? VIS_FLAG_EMIT_SDF : 0u);
}

static inline void pack_draw_and_prev(
    const PoraActorCullInput *inp,
    PoraDrawInstance *out_inst,
    PoraNanitePrevInstanceGpu *out_prev
) {
    const float inv255 = 1.0f / 255.0f;
    float r = (float)(inp->albedo_rough_rgba8 & 0xFFu) * inv255;
    float g = (float)((inp->albedo_rough_rgba8 >> 8u) & 0xFFu) * inv255;
    float b = (float)((inp->albedo_rough_rgba8 >> 16u) & 0xFFu) * inv255;
    float rough = (float)((inp->albedo_rough_rgba8 >> 24u) & 0xFFu) * inv255;

    float metal = (float)(inp->pbr_flash_mesh_u32 & 0xFFu) * inv255;
    float emit = (float)((inp->pbr_flash_mesh_u32 >> 8u) & 0xFFu) * (8.0f * inv255);
    float flash = (float)((inp->pbr_flash_mesh_u32 >> 16u) & 0xFFu) * inv255;
    float mesh_id = (float)((inp->pbr_flash_mesh_u32 >> 24u) & 0xFFu);

    uint32_t tag12 = inp->tag12_bone12_sdf8 & 0xFFFu;
    uint32_t bslot = (inp->tag12_bone12_sdf8 >> 12u) & 0xFFFu;
    float packed_tag = ((inp->flags & CULL_FLAG_SKINNED) != 0u && bslot > 0u)
        ? (float)((bslot << 12u) | tag12)
        : (float)tag12;
    float prev_bone_f = bslot > 0u ? (float)(bslot - 1u) : 0.0f;

    out_inst->pos_yaw[0] = inp->pos_x;
    out_inst->pos_yaw[1] = inp->pos_y;
    out_inst->pos_yaw[2] = inp->pos_z;
    out_inst->pos_yaw[3] = inp->yaw;
    out_inst->scale_mesh[0] = inp->scale_x;
    out_inst->scale_mesh[1] = inp->scale_y;
    out_inst->scale_mesh[2] = inp->scale_z;
    out_inst->scale_mesh[3] = mesh_id;
    out_inst->albedo_rough[0] = r;
    out_inst->albedo_rough[1] = g;
    out_inst->albedo_rough[2] = b;
    out_inst->albedo_rough[3] = rough;
    out_inst->metal_emit_flash[0] = metal;
    out_inst->metal_emit_flash[1] = emit;
    out_inst->metal_emit_flash[2] = flash;
    out_inst->metal_emit_flash[3] = packed_tag;

    out_prev->prev_pos_yaw[0] = inp->prev_x;
    out_prev->prev_pos_yaw[1] = inp->prev_y;
    out_prev->prev_pos_yaw[2] = inp->prev_z;
    out_prev->prev_pos_yaw[3] = inp->prev_yaw;
    out_prev->prev_scale_pad[0] = inp->scale_x;
    out_prev->prev_scale_pad[1] = inp->scale_y;
    out_prev->prev_scale_pad[2] = inp->scale_z;
    out_prev->prev_scale_pad[3] = prev_bone_f;
}

static inline void pack_sdf_occluder(const PoraActorCullInput *inp, PoraSdfOccluderGpu *out_sdf) {
    uint32_t sdf_kind = (inp->tag12_bone12_sdf8 >> 24u) & 3u;
    uint32_t h6 = (inp->tag12_bone12_sdf8 >> 26u) & 0x3Fu;
    float mat_hint = (float)h6 * 0.015625f;
    float sx = inp->scale_x * 0.5f > 0.05f ? inp->scale_x * 0.5f : 0.05f;
    float sy = inp->scale_y * 0.5f > 0.05f ? inp->scale_y * 0.5f : 0.05f;
    float sz = inp->scale_z * 0.5f > 0.05f ? inp->scale_z * 0.5f : 0.05f;

    float hx = sx, hy = sy, hz = sz, bound_r = 0.0f;
    if (sdf_kind == 3u) { // SDF_KIND_CAPSULE_Y
        float r = sx > sz ? sx : sz;
        float hh = sy > r ? sy : r;
        hx = r; hy = hh; hz = r;
        bound_r = r > hh ? r : hh;
    } else if (sdf_kind == 1u) { // SDF_KIND_CYLINDER_Y
        float r = sx > sz ? sx : sz;
        hx = r; hy = sy; hz = r;
        bound_r = sqrtf(r * r + sy * sy);
    } else if (sdf_kind == 2u) { // SDF_KIND_SPHERE
        float r = sx > sy ? (sx > sz ? sx : sz) : (sy > sz ? sy : sz);
        hx = r; hy = r; hz = r;
        bound_r = r;
    } else { // SDF_KIND_BOX
        bound_r = sqrtf(hx * hx + hy * hy + hz * hz);
    }

    float kind_hint = (float)sdf_kind + mat_hint;
    out_sdf->center_radius[0] = inp->pos_x;
    out_sdf->center_radius[1] = inp->pos_y;
    out_sdf->center_radius[2] = inp->pos_z;
    out_sdf->center_radius[3] = bound_r;
    out_sdf->half_extents_kind[0] = hx;
    out_sdf->half_extents_kind[1] = hy;
    out_sdf->half_extents_kind[2] = hz;
    out_sdf->half_extents_kind[3] = kind_hint;
}

typedef struct {
    const PoraActorCullInput *inputs;
    PoraSceneCullParams params;
    PoraDrawInstance *out_instances;
    PoraNanitePrevInstanceGpu *out_prev_instances;
    PoraSdfOccluderGpu *out_sdf;
    uint32_t *out_vis_flags;
    size_t out_vis_flags_cap;
    uint32_t inst_lim;
    uint32_t sdf_lim;
    uint32_t grain;
    uint32_t *chunk_vis_counts;
    uint32_t *chunk_sdf_counts;
    const uint32_t *chunk_vis_offsets;
    const uint32_t *chunk_sdf_offsets;
} ExtractSceneCtx;

static void kernel_extract_cull_pass1(uint32_t start, uint32_t end, uint32_t worker_id, void *raw_ctx) {
    (void)worker_id;
    ExtractSceneCtx *ctx = (ExtractSceneCtx *)raw_ctx;
    uint32_t cid = start / ctx->grain;
    if (cid >= PORA_JOBS_COMPACT_MAX_CHUNKS) return;
    uint32_t v_cnt = 0u;
    uint32_t s_cnt = 0u;
    for (uint32_t i = start; i < end; i++) {
        uint32_t vf = eval_actor_cull_flags(&ctx->inputs[i], &ctx->params);
        if ((size_t)i < ctx->out_vis_flags_cap) {
            ctx->out_vis_flags[i] = vf;
        }
        if ((vf & VIS_FLAG_VISIBLE) != 0u) v_cnt += 1u;
        if ((vf & VIS_FLAG_EMIT_SDF) != 0u) s_cnt += 1u;
    }
    ctx->chunk_vis_counts[cid] = v_cnt;
    ctx->chunk_sdf_counts[cid] = s_cnt;
}

static void kernel_extract_cull_pass2(uint32_t start, uint32_t end, uint32_t worker_id, void *raw_ctx) {
    (void)worker_id;
    const ExtractSceneCtx *ctx = (const ExtractSceneCtx *)raw_ctx;
    uint32_t cid = start / ctx->grain;
    if (cid >= PORA_JOBS_COMPACT_MAX_CHUNKS) return;
    uint32_t v_idx = ctx->chunk_vis_offsets[cid];
    uint32_t s_idx = ctx->chunk_sdf_offsets[cid];

    if (v_idx >= ctx->inst_lim && s_idx >= ctx->sdf_lim) return;

    for (uint32_t i = start; i < end; i++) {
        uint32_t vf = (size_t)i < ctx->out_vis_flags_cap
            ? ctx->out_vis_flags[i]
            : eval_actor_cull_flags(&ctx->inputs[i], &ctx->params);
        if ((vf & VIS_FLAG_VISIBLE) != 0u) {
            if (v_idx < ctx->inst_lim) {
                pack_draw_and_prev(&ctx->inputs[i], &ctx->out_instances[v_idx], &ctx->out_prev_instances[v_idx]);
            }
            v_idx += 1u;
            if ((vf & VIS_FLAG_EMIT_SDF) != 0u) {
                if (s_idx < ctx->sdf_lim) {
                    pack_sdf_occluder(&ctx->inputs[i], &ctx->out_sdf[s_idx]);
                }
                s_idx += 1u;
            }
        }
    }
}

uint32_t pora_jobs_parallel_extract_instances_and_sdf(
    uint64_t pool_handle,
    const PoraActorCullInput *inputs,
    size_t input_count,
    const PoraSceneCullParams *params,
    PoraDrawInstance *out_instances,
    size_t out_instance_cap,
    PoraNanitePrevInstanceGpu *out_prev_instances,
    size_t out_prev_cap,
    PoraSdfOccluderGpu *out_sdf,
    size_t out_sdf_cap,
    uint32_t *out_vis_flags,
    size_t out_vis_flags_cap,
    uint32_t grain_size,
    PoraSceneExtractSummary *out_summary,
    PoraJobDispatchStats *out_stats
) {
    if (out_summary) memset(out_summary, 0, sizeof(*out_summary));
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (pool_handle == 0u || !inputs || !params || input_count == 0u || input_count > 0xFFFFFFFFu) {
        return 0u;
    }

    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;
    pora_sync_lock(&pool->dispatch_lock);

    uint32_t n = (uint32_t)input_count;
    uint32_t grain = grain_size == 0u ? 64u : grain_size;
    uint32_t max_chunks = pool->num_threads * (PORA_JOBS_DEQUE_CAP / 2u);
    if (max_chunks > PORA_JOBS_COMPACT_MAX_CHUNKS) max_chunks = PORA_JOBS_COMPACT_MAX_CHUNKS;
    uint32_t num_chunks = (n + grain - 1u) / grain;
    if (num_chunks > max_chunks) {
        grain = (n + max_chunks - 1u) / max_chunks;
        num_chunks = (n + grain - 1u) / grain;
    }

    size_t inst_cap = (out_instances && out_prev_instances)
        ? (out_instance_cap < out_prev_cap ? out_instance_cap : out_prev_cap)
        : 0u;
    if ((size_t)params->max_instances < inst_cap) inst_cap = (size_t)params->max_instances;
    size_t sdf_cap = out_sdf ? out_sdf_cap : 0u;
    if ((size_t)params->max_sdf_occluders < sdf_cap) sdf_cap = (size_t)params->max_sdf_occluders;

    ExtractSceneCtx ctx;
    ctx.inputs = inputs;
    ctx.params = *params;
    ctx.out_instances = out_instances;
    ctx.out_prev_instances = out_prev_instances;
    ctx.out_sdf = out_sdf;
    ctx.out_vis_flags = out_vis_flags;
    ctx.out_vis_flags_cap = out_vis_flags ? out_vis_flags_cap : 0u;
    ctx.inst_lim = (uint32_t)inst_cap;
    ctx.sdf_lim = (uint32_t)sdf_cap;
    ctx.grain = grain;
    ctx.chunk_vis_counts = pool->compact_vis_counts;
    ctx.chunk_sdf_counts = pool->compact_sdf_counts;
    ctx.chunk_vis_offsets = pool->compact_vis_offsets;
    ctx.chunk_sdf_offsets = pool->compact_sdf_offsets;

    uint64_t t0 = pora_jobs_now_us();

    // Phase 1: Parallel frustum/distance cull + per-chunk visibility & SDF counts
    (void)pora_jobs_parallel_for_locked(pool, n, grain, kernel_extract_cull_pass1, &ctx);
    uint32_t stolen1 = pool->last_stats.chunks_stolen;
    uint32_t active1 = pool->last_stats.active_workers;

    // Exact deterministic prefix sum over chunk counts (0 heap allocations!)
    uint32_t total_vis = 0u;
    uint32_t total_sdf = 0u;
    for (uint32_t c = 0u; c < num_chunks; c++) {
        pool->compact_vis_offsets[c] = total_vis;
        pool->compact_sdf_offsets[c] = total_sdf;
        total_vis += pool->compact_vis_counts[c];
        total_sdf += pool->compact_sdf_counts[c];
    }

    // Phase 2: Parallel deterministic compaction directly into final GPU slices!
    (void)pora_jobs_parallel_for_locked(pool, n, grain, kernel_extract_cull_pass2, &ctx);
    uint64_t elapsed_us = pora_jobs_now_us() - t0;

    uint32_t vis_emitted = total_vis < ctx.inst_lim ? total_vis : ctx.inst_lim;
    uint32_t sdf_emitted = total_sdf < ctx.sdf_lim ? total_sdf : ctx.sdf_lim;
    uint32_t culled = n - total_vis;

    // Bit-exact FNV-1a over compacted DrawInstance + NanitePrevInstanceGpu + SdfOccluderGpu + vis_flags
    uint64_t h64 = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < vis_emitted; i++) {
        const PoraDrawInstance *d = &out_instances[i];
        const PoraNanitePrevInstanceGpu *pr = &out_prev_instances[i];
        for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(d->pos_yaw[k]));
        for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(d->scale_mesh[k]));
        for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(d->albedo_rough[k]));
        for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(d->metal_emit_flash[k]));
        for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(pr->prev_pos_yaw[k]));
        for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(pr->prev_scale_pad[k]));
    }
    for (uint32_t i = 0u; i < sdf_emitted; i++) {
        const PoraSdfOccluderGpu *s = &out_sdf[i];
        for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(s->center_radius[k]));
        for (uint32_t k = 0u; k < 4u; k++) h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(s->half_extents_kind[k]));
    }
    size_t vf_lim = (size_t)n < ctx.out_vis_flags_cap ? (size_t)n : ctx.out_vis_flags_cap;
    for (size_t i = 0u; i < vf_lim; i++) {
        h64 = fnv64_mix(h64, (uint64_t)out_vis_flags[i]);
    }

    pool->last_stats.items_processed = n;
    pool->last_stats.chunks_total = num_chunks * 2u;
    pool->last_stats.chunks_stolen += stolen1;
    if (active1 > pool->last_stats.active_workers) pool->last_stats.active_workers = active1;
    pool->last_stats.elapsed_us = elapsed_us;
    pool->last_stats.output_fnv64 = h64;
    pool->last_parallel_eval_us = elapsed_us;

    if (out_summary) {
        out_summary->visible_instances = vis_emitted;
        out_summary->culled_instances = culled;
        out_summary->sdf_emitted = sdf_emitted;
        out_summary->total_evaluated = n;
    }
    if (out_stats) *out_stats = pool->last_stats;

    pora_sync_unlock(&pool->dispatch_lock);
    return vis_emitted;
}

// ============================================================================
// Wave 8 Production Kernel #3: Parallel Destruction Debris & Wind Foliage Step
// (Unified Chase-Lev Work-Stealing Batch — 100% Bit-Identical to `pora_physics`!)
// ============================================================================

#define DEBRIS_FLAG_ACTIVE   1u
#define DEBRIS_FLAG_SLEEPING 2u

static inline void clamp3_debris(float *x, float *y, float *z, float max_len) {
    if (!isfinite(*x) || !isfinite(*y) || !isfinite(*z)) {
        *x = 0.0f; *y = 0.0f; *z = 0.0f;
        return;
    }
    float l2 = (*x) * (*x) + (*y) * (*y) + (*z) * (*z);
    float m2 = max_len * max_len;
    if (l2 > m2 && l2 > 1.0e-8f) {
        float s = max_len / sqrtf(l2);
        *x = (*x) * s;
        *y = (*y) * s;
        *z = (*z) * s;
    }
}

typedef struct {
    PoraDebrisChunkState *chunks;
    uint32_t chunk_count;
    PoraDebrisStepParams debris_p;
    int step_debris;
    float debris_sub_dt;
    uint32_t debris_substeps;
    float debris_lin_damp;
    float debris_ang_damp;
    uint32_t debris_sub_ms;

    PoraFoliageTuftState *tufts;
    uint32_t tuft_count;
    PoraFoliageStepParams foliage_p;
    int step_foliage;
    float foliage_safe_dt;
    float wx_dir;
    float wz_dir;
    float perp_x;
    float perp_z;
    int do_trample;
    float trample_r2;
    float safe_trample_str;
} PhysicsBatchCtx;

static void kernel_step_destruction_and_foliage(uint32_t start, uint32_t end, uint32_t worker_id, void *raw_ctx) {
    (void)worker_id;
    const PhysicsBatchCtx *ctx = (const PhysicsBatchCtx *)raw_ctx;
    const uint32_t n_chunks = ctx->chunk_count;

    for (uint32_t idx = start; idx < end; idx++) {
        if (idx < n_chunks) {
            if (!ctx->step_debris) continue;
            PoraDebrisChunkState c = ctx->chunks[idx];
            uint32_t fl = c.sleep_flags & 0xFFu;
            if ((fl & DEBRIS_FLAG_ACTIVE) == 0u || (fl & DEBRIS_FLAG_SLEEPING) != 0u) {
                continue;
            }

            float hx = (float)(c.he_xy_mm & 0xFFFFu) * 0.001f;
            float hy = (float)((c.he_xy_mm >> 16u) & 0xFFFFu) * 0.001f;
            float hz = (float)(c.he_z_mat_packed & 0xFFFFu) * 0.001f;
            float rest = (float)((c.he_z_mat_packed >> 16u) & 0xFFu) * (1.0f / 255.0f);
            float fric = (float)((c.he_z_mat_packed >> 24u) & 0xFFu) * (1.0f / 255.0f);
            uint32_t sleep_ms = (c.sleep_flags >> 8u) & 0xFFFFu;
            uint32_t prop_hi = c.sleep_flags & 0xFF000000u;

            const float sub_dt = ctx->debris_sub_dt;
            const float lin_damp = ctx->debris_lin_damp;
            const float ang_damp = ctx->debris_ang_damp;
            const float grav_y = ctx->debris_p.gravity_y;
            const float floor_y = ctx->debris_p.floor_y;
            const float arena_half = ctx->debris_p.arena_half;

            for (uint32_t s = 0u; s < ctx->debris_substeps; s++) {
                if ((fl & DEBRIS_FLAG_SLEEPING) != 0u) break;

                float nvx = c.vel_x * lin_damp;
                float nvy = (c.vel_y + grav_y * sub_dt) * lin_damp;
                float nvz = c.vel_z * lin_damp;
                clamp3_debris(&nvx, &nvy, &nvz, 38.0f);
                c.vel_x = nvx; c.vel_y = nvy; c.vel_z = nvz;

                float nax = c.ang_x * ang_damp;
                float nay = c.ang_y * ang_damp;
                float naz = c.ang_z * ang_damp;
                clamp3_debris(&nax, &nay, &naz, 18.0f);
                c.ang_x = nax; c.ang_y = nay; c.ang_z = naz;

                c.pos_x = c.pos_x + c.vel_x * sub_dt;
                c.pos_y = c.pos_y + c.vel_y * sub_dt;
                c.pos_z = c.pos_z + c.vel_z * sub_dt;

                float h = 0.5f * sub_dt;
                float qx = c.rot_x + ( c.ang_x * c.rot_w + c.ang_y * c.rot_z - c.ang_z * c.rot_y) * h;
                float qy = c.rot_y + (-c.ang_x * c.rot_z + c.ang_y * c.rot_w + c.ang_z * c.rot_x) * h;
                float qz = c.rot_z + ( c.ang_x * c.rot_y - c.ang_y * c.rot_x + c.ang_z * c.rot_w) * h;
                float qw = c.rot_w + (-c.ang_x * c.rot_x - c.ang_y * c.rot_y - c.ang_z * c.rot_z) * h;
                float qn2 = qx * qx + qy * qy + qz * qz + qw * qw;
                if (isfinite(qn2) && qn2 >= 1.0e-8f) {
                    float inv_q = 1.0f / sqrtf(qn2);
                    c.rot_x = qx * inv_q; c.rot_y = qy * inv_q; c.rot_z = qz * inv_q; c.rot_w = qw * inv_q;
                } else {
                    c.rot_x = 0.0f; c.rot_y = 0.0f; c.rot_z = 0.0f; c.rot_w = 1.0f;
                }

                float r10 = 2.0f * (c.rot_x * c.rot_y + c.rot_w * c.rot_z);
                float r11 = 1.0f - 2.0f * (c.rot_x * c.rot_x + c.rot_z * c.rot_z);
                float r12 = 2.0f * (c.rot_y * c.rot_z - c.rot_w * c.rot_x);
                float eff_hy = fabsf(r10) * hx + fabsf(r11) * hy + fabsf(r12) * hz;

                int on_floor = 0;
                if (c.pos_y - eff_hy <= floor_y + 0.005f) {
                    if (c.pos_y - eff_hy < floor_y) {
                        c.pos_y = floor_y + eff_hy;
                    }
                    on_floor = 1;
                    if (c.vel_y < 0.0f) {
                        float bounce_y = -c.vel_y * rest;
                        c.vel_y = bounce_y < 0.35f ? 0.0f : bounce_y;
                    }
                    float g_fric = det_max(0.0f, 1.0f - fric * sub_dt * 11.0f);
                    c.vel_x = c.vel_x * g_fric;
                    c.vel_z = c.vel_z * g_fric;
                    float a_fric = det_max(0.0f, 1.0f - fric * sub_dt * 14.0f);
                    c.ang_x = c.ang_x * a_fric;
                    c.ang_y = c.ang_y * a_fric;
                    c.ang_z = c.ang_z * a_fric;
                }

                if (arena_half > 0.5f) {
                    float lim_x = det_max(0.5f, arena_half - hx);
                    float lim_z = det_max(0.5f, arena_half - hz);
                    if (c.pos_x < -lim_x) {
                        c.pos_x = -lim_x;
                        if (c.vel_x < 0.0f) c.vel_x = -c.vel_x * rest;
                    } else if (c.pos_x > lim_x) {
                        c.pos_x = lim_x;
                        if (c.vel_x > 0.0f) c.vel_x = -c.vel_x * rest;
                    }
                    if (c.pos_z < -lim_z) {
                        c.pos_z = -lim_z;
                        if (c.vel_z < 0.0f) c.vel_z = -c.vel_z * rest;
                    } else if (c.pos_z > lim_z) {
                        c.pos_z = lim_z;
                        if (c.vel_z > 0.0f) c.vel_z = -c.vel_z * rest;
                    }
                }

                float lin_sq = c.vel_x * c.vel_x + c.vel_y * c.vel_y + c.vel_z * c.vel_z;
                float ang_sq = c.ang_x * c.ang_x + c.ang_y * c.ang_y + c.ang_z * c.ang_z;
                if (on_floor && lin_sq < 0.04f && ang_sq < 0.12f) {
                    sleep_ms = sleep_ms + ctx->debris_sub_ms > 65000u ? 65000u : sleep_ms + ctx->debris_sub_ms;
                    if (sleep_ms >= 400u) {
                        c.vel_x = 0.0f; c.vel_y = 0.0f; c.vel_z = 0.0f;
                        c.ang_x = 0.0f; c.ang_y = 0.0f; c.ang_z = 0.0f;
                        fl = fl | DEBRIS_FLAG_SLEEPING;
                    }
                } else {
                    sleep_ms = 0u;
                }
            }

            c.sleep_flags = fl | ((sleep_ms & 0xFFFFu) << 8u) | prop_hi;
            ctx->chunks[idx] = c;
        } else {
            if (!ctx->step_foliage) continue;
            uint32_t fi = idx - n_chunks;
            PoraFoliageTuftState t = ctx->tufts[fi];
            const PoraFoliageStepParams fp = ctx->foliage_p;

            if (ctx->do_trample) {
                float dx = t.base_x - fp.trample_x;
                float dz = t.base_z - fp.trample_z;
                float d2 = dx * dx + dz * dz;
                if (d2 < ctx->trample_r2) {
                    float dist = sqrtf(d2);
                    float falloff = 1.0f - (dist / fp.trample_radius);
                    float dir_x = dist > 1.0e-3f ? dx / dist : 1.0f;
                    float dir_z = dist > 1.0e-3f ? dz / dist : 0.0f;
                    t.vel_x = det_clamp(t.vel_x + dir_x * ctx->safe_trample_str * falloff, -14.0f, 14.0f);
                    t.vel_z = det_clamp(t.vel_z + dir_z * ctx->safe_trample_str * falloff, -14.0f, 14.0f);
                }
            }

            float travel = (t.base_x * ctx->wx_dir + t.base_z * ctx->wz_dir) * 0.28f - fp.time_s * fp.wind_gust_freq;
            float wave = 0.5f + 0.5f * det_sin(travel + t.phase * 0.35f);
            float flutter = det_sin(fp.time_s * 5.3f + t.phase + t.base_x * 0.7f);
            float wind_mag = (fp.wind_base_speed + fp.wind_gust_strength * wave) * 0.65f;
            float fx = ctx->wx_dir * wind_mag + ctx->perp_x * (fp.wind_turbulence * flutter * 2.1f);
            float fz = ctx->wz_dir * wind_mag + ctx->perp_z * (fp.wind_turbulence * flutter * 2.1f);

            float ax = fx - t.stiffness * t.bend_x - t.damping * t.vel_x;
            float az = fz - t.stiffness * t.bend_z - t.damping * t.vel_z;

            t.vel_x = det_clamp(t.vel_x + ax * ctx->foliage_safe_dt, -16.0f, 16.0f);
            t.vel_z = det_clamp(t.vel_z + az * ctx->foliage_safe_dt, -16.0f, 16.0f);
            t.bend_x = t.bend_x + t.vel_x * ctx->foliage_safe_dt;
            t.bend_z = t.bend_z + t.vel_z * ctx->foliage_safe_dt;

            float max_b = t.height_m * 0.82f;
            float b2 = t.bend_x * t.bend_x + t.bend_z * t.bend_z;
            if (b2 > max_b * max_b && b2 > 1.0e-8f) {
                float s = max_b / sqrtf(b2);
                t.bend_x = t.bend_x * s;
                t.bend_z = t.bend_z * s;
                t.vel_x = t.vel_x * 0.65f;
                t.vel_z = t.vel_z * 0.65f;
            }

            ctx->tufts[fi] = t;
        }
    }
}

uint32_t pora_jobs_parallel_step_destruction_and_foliage(
    uint64_t pool_handle,
    PoraDebrisChunkState *chunks,
    size_t chunk_count,
    const PoraDebrisStepParams *debris_params,
    PoraFoliageTuftState *tufts,
    size_t tuft_count,
    const PoraFoliageStepParams *foliage_params,
    uint32_t grain_size,
    PoraJobDispatchStats *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (pool_handle == 0u || !debris_params || !foliage_params) return 0u;
    if (chunk_count > 0u && !chunks) chunk_count = 0u;
    if (tuft_count > 0u && !tufts) tuft_count = 0u;
    size_t total = chunk_count + tuft_count;
    if (total == 0u || total > 0xFFFFFFFFu) return 0u;

    PhysicsBatchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.chunks = chunks;
    ctx.chunk_count = (uint32_t)chunk_count;
    ctx.debris_p = *debris_params;
    if (chunk_count > 0u && isfinite(debris_params->dt) && debris_params->dt > 0.0f) {
        ctx.step_debris = 1;
        float safe_dt = det_clamp(debris_params->dt, 0.0005f, 0.05f);
        uint32_t sub = debris_params->substeps == 0u ? 1u : (debris_params->substeps > 8u ? 8u : debris_params->substeps);
        ctx.debris_substeps = sub;
        ctx.debris_sub_dt = safe_dt / (float)sub;
        ctx.debris_lin_damp = det_max(0.0f, 1.0f - debris_params->lin_damp_rate * ctx.debris_sub_dt);
        ctx.debris_ang_damp = det_max(0.0f, 1.0f - debris_params->ang_damp_rate * ctx.debris_sub_dt);
        ctx.debris_sub_ms = (uint32_t)roundf(ctx.debris_sub_dt * 1000.0f);
    }

    ctx.tufts = tufts;
    ctx.tuft_count = (uint32_t)tuft_count;
    ctx.foliage_p = *foliage_params;
    if (tuft_count > 0u && isfinite(foliage_params->dt) && foliage_params->dt > 0.0f) {
        ctx.step_foliage = 1;
        ctx.foliage_safe_dt = det_clamp(foliage_params->dt, 0.0005f, 0.033f);
        float w_len = sqrtf(foliage_params->wind_dir_x * foliage_params->wind_dir_x + foliage_params->wind_dir_z * foliage_params->wind_dir_z);
        ctx.wx_dir = w_len > 1.0e-4f ? foliage_params->wind_dir_x / w_len : 1.0f;
        ctx.wz_dir = w_len > 1.0e-4f ? foliage_params->wind_dir_z / w_len : 0.0f;
        ctx.perp_x = -ctx.wz_dir;
        ctx.perp_z = ctx.wx_dir;
        ctx.do_trample = isfinite(foliage_params->trample_radius) && foliage_params->trample_radius > 0.05f;
        ctx.trample_r2 = foliage_params->trample_radius * foliage_params->trample_radius;
        ctx.safe_trample_str = isfinite(foliage_params->trample_strength)
            ? det_clamp(foliage_params->trample_strength, 0.0f, 24.0f)
            : 0.0f;
    }

    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;
    pora_sync_lock(&pool->dispatch_lock);

    uint32_t processed = pora_jobs_parallel_for_locked(
        pool,
        (uint32_t)total,
        grain_size == 0u ? 64u : grain_size,
        kernel_step_destruction_and_foliage,
        &ctx
    );

    uint64_t h64 = 0xCBF29CE484222325ULL;
    for (size_t i = 0u; i < chunk_count; i++) {
        const PoraDebrisChunkState *c = &chunks[i];
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->pos_x));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->pos_y));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->pos_z));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->vel_x));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->vel_y));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->vel_z));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->rot_x));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->rot_y));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->rot_z));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->rot_w));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->ang_x));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->ang_y));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(c->ang_z));
        h64 = fnv64_mix(h64, (uint64_t)c->sleep_flags);
    }
    for (size_t i = 0u; i < tuft_count; i++) {
        const PoraFoliageTuftState *t = &tufts[i];
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(t->bend_x));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(t->bend_z));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(t->vel_x));
        h64 = fnv64_mix(h64, (uint64_t)pora_f32_bits(t->vel_z));
    }

    pool->last_stats.output_fnv64 = h64;
    if (out_stats) *out_stats = pool->last_stats;
    pora_sync_unlock(&pool->dispatch_lock);
    return processed;
}

// ============================================================================
// Existing Generic Engine Parallel Kernels (Transform+Cull+IK & Broadphase)
// ============================================================================

typedef struct {
    const PoraJobEntityIn *in_entities;
    PoraJobInstanceOut *out_instances;
    PoraJobFrameParams params;
} TransformCullIkCtx;

static void kernel_transform_cull_ik(uint32_t start, uint32_t end, uint32_t worker_id, void *raw_ctx) {
    (void)worker_id;
    const TransformCullIkCtx *ctx = (const TransformCullIkCtx *)raw_ctx;
    const PoraJobEntityIn *in = ctx->in_entities;
    PoraJobInstanceOut *out = ctx->out_instances;
    const PoraJobFrameParams p = ctx->params;
    const uint32_t iters = p.ik_iterations < 1u ? 1u : (p.ik_iterations > 128u ? 128u : p.ik_iterations);

    for (uint32_t i = start; i < end; i++) {
        const PoraJobEntityIn e = in[i];

        float phase = e.anim_phase + p.time_s * 3.25f;
        float sy = sinf(e.yaw);
        float cy = cosf(e.yaw);
        float bob = sinf(phase * 2.0f) * 0.08f * e.scale;
        float wx = e.px + cy * 0.05f * sinf(phase);
        float wy = e.py + bob;
        float wz = e.pz + sy * 0.05f * cosf(phase);

        float l1 = 0.42f * e.scale;
        float l2 = 0.40f * e.scale;
        float acc_elbow_x = 0.0f, acc_elbow_y = 0.0f, acc_elbow_z = 0.0f;
        float acc_wrist_x = 0.0f, acc_wrist_y = 0.0f, acc_wrist_z = 0.0f;
        float acc_hip_w = 0.0f;
        float cur_phase = phase;

        for (uint32_t k = 0u; k < iters; k++) {
            float limb_ang = cur_phase + (float)k * 0.17f;
            float sa = sinf(limb_ang);
            float ca = cosf(limb_ang);

            float tx = (e.target_x - wx) + ca * 0.12f;
            float ty = (e.target_y - wy) + sa * 0.09f;
            float tz = (e.target_z - wz) + (sa * ca) * 0.07f;

            float d_sq = tx * tx + ty * ty + tz * tz;
            float d = sqrtf(d_sq + 1.0e-6f);
            float min_r = fabsf(l1 - l2) + 0.02f;
            float max_r = (l1 + l2) - 0.01f;
            float dc = d < min_r ? min_r : (d > max_r ? max_r : d);

            float cos_a = (l1 * l1 + dc * dc - l2 * l2) / (2.0f * l1 * dc);
            if (cos_a < -1.0f) cos_a = -1.0f;
            if (cos_a > 1.0f) cos_a = 1.0f;
            float alpha = acosf(cos_a);
            float base_yaw = atan2f(tz, tx);
            float joint_ang = base_yaw + alpha * 0.5f;

            float s_j = sinf(joint_ang);
            float c_j = cosf(joint_ang);
            float inv_d = 1.0f / d;
            acc_elbow_x += wx + c_j * l1;
            acc_elbow_y += wy + (ty * inv_d) * l1 + sinf(alpha) * 0.15f;
            acc_elbow_z += wz + s_j * l1;

            acc_wrist_x += wx + tx * (dc * inv_d);
            acc_wrist_y += wy + ty * (dc * inv_d);
            acc_wrist_z += wz + tz * (dc * inv_d);
            acc_hip_w += cosf(0.5f * (e.yaw + alpha * 0.25f));
            cur_phase += alpha * 0.05f;
        }
        float inv_iters = 1.0f / (float)iters;
        float elbow_x = acc_elbow_x * inv_iters;
        float elbow_y = acc_elbow_y * inv_iters;
        float elbow_z = acc_elbow_z * inv_iters;
        float wrist_x = acc_wrist_x * inv_iters;
        float wrist_y = acc_wrist_y * inv_iters;
        float wrist_z = acc_wrist_z * inv_iters;
        float hip_w = acc_hip_w * inv_iters;

        float dx = wx - p.cam_x;
        float dy = wy - p.cam_y;
        float dz = wz - p.cam_z;
        float dist_sq = dx * dx + dy * dy + dz * dz;
        float dist = sqrtf(dist_sq + 1.0e-6f);

        uint32_t culled = 0u;
        if (dist > p.max_dist + e.bound_radius) {
            culled = 1u;
        } else if (dist > e.bound_radius * 2.0f) {
            float dot = (dx * p.fwd_x + dy * p.fwd_y + dz * p.fwd_z) / dist;
            if (dot < p.cos_half_fov) culled = 1u;
        }

        float eff_dist = dist * (e.lod_bias > 0.1f ? e.lod_bias : 1.0f);
        uint32_t lod_ring = 3u;
        if (eff_dist <= 128.0f) lod_ring = 0u;
        else if (eff_dist <= 384.0f) lod_ring = 1u;
        else if (eff_dist <= 2048.0f) lod_ring = 2u;

        uint32_t h = 2166136261u;
        h = fnv32_mix(h, e.entity_id);
        h = fnv32_mix(h, pora_f32_bits(wx));
        h = fnv32_mix(h, pora_f32_bits(wy));
        h = fnv32_mix(h, pora_f32_bits(wz));
        h = fnv32_mix(h, pora_f32_bits(elbow_x));
        h = fnv32_mix(h, pora_f32_bits(elbow_y));
        h = fnv32_mix(h, pora_f32_bits(wrist_z));
        h = fnv32_mix(h, pora_f32_bits(hip_w));
        h = fnv32_mix(h, (lod_ring << 1u) | culled);

        PoraJobInstanceOut o;
        o.world_x = wx;
        o.world_y = wy;
        o.world_z = wz;
        o.yaw_out = e.yaw + 0.01f * hip_w;
        o.ik_elbow_x = elbow_x;
        o.ik_elbow_y = elbow_y;
        o.ik_elbow_z = elbow_z;
        o.ik_wrist_x = wrist_x;
        o.ik_wrist_y = wrist_y;
        o.ik_wrist_z = wrist_z;
        o.hip_rot_w = hip_w;
        o.dist_sq = dist_sq;
        o.lod_ring = lod_ring;
        o.culled = culled;
        o.reserved = 0u;
        o.elem_hash = h;
        out[i] = o;
    }
}

uint32_t pora_jobs_parallel_transform_cull_ik(
    uint64_t pool_handle,
    const PoraJobEntityIn *in_entities,
    size_t in_count,
    PoraJobInstanceOut *out_instances,
    size_t out_count,
    const PoraJobFrameParams *params,
    uint32_t grain_size,
    PoraJobDispatchStats *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (pool_handle == 0u || !in_entities || !out_instances || !params) return 0u;
    size_t n = in_count < out_count ? in_count : out_count;
    if (n == 0u || n > 0xFFFFFFFFu) return 0u;

    TransformCullIkCtx ctx;
    ctx.in_entities = in_entities;
    ctx.out_instances = out_instances;
    ctx.params = *params;

    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;
    pora_sync_lock(&pool->dispatch_lock);

    uint32_t processed = pora_jobs_parallel_for_locked(
        pool,
        (uint32_t)n,
        grain_size == 0u ? 128u : grain_size,
        kernel_transform_cull_ik,
        &ctx
    );

    uint64_t h64 = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < processed; i++) {
        h64 = fnv64_mix(h64, (uint64_t)out_instances[i].elem_hash);
    }

    pool->last_stats.output_fnv64 = h64;
    if (out_stats) *out_stats = pool->last_stats;
    pora_sync_unlock(&pool->dispatch_lock);
    return processed;
}

typedef struct {
    const float *pos_rad_xyzw;
    uint32_t *out_visible;
    float *out_dist_sq;
    PoraJobFrameParams params;
} BroadphaseCullCtx;

static void kernel_broadphase_cull(uint32_t start, uint32_t end, uint32_t worker_id, void *raw_ctx) {
    (void)worker_id;
    const BroadphaseCullCtx *ctx = (const BroadphaseCullCtx *)raw_ctx;
    const PoraJobFrameParams p = ctx->params;
    for (uint32_t i = start; i < end; i++) {
        size_t b = (size_t)i * 4u;
        float x = ctx->pos_rad_xyzw[b + 0u];
        float y = ctx->pos_rad_xyzw[b + 1u];
        float z = ctx->pos_rad_xyzw[b + 2u];
        float r = ctx->pos_rad_xyzw[b + 3u];
        float dx = x - p.cam_x;
        float dy = y - p.cam_y;
        float dz = z - p.cam_z;
        float d2 = dx * dx + dy * dy + dz * dz;
        float d = sqrtf(d2 + 1.0e-6f);
        uint32_t vis = 1u;
        if (d > p.max_dist + r) {
            vis = 0u;
        } else if (d > r * 2.0f) {
            float dot = (dx * p.fwd_x + dy * p.fwd_y + dz * p.fwd_z) / d;
            if (dot < p.cos_half_fov) vis = 0u;
        }
        ctx->out_visible[i] = vis;
        ctx->out_dist_sq[i] = d2;
    }
}

uint32_t pora_jobs_parallel_broadphase_cull(
    uint64_t pool_handle,
    const float *pos_rad_xyzw,
    size_t pos_floats_len,
    uint32_t *out_visible,
    size_t out_vis_len,
    float *out_dist_sq,
    size_t out_dist_len,
    const PoraJobFrameParams *params,
    uint32_t grain_size,
    PoraJobDispatchStats *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (pool_handle == 0u || !pos_rad_xyzw || !out_visible || !out_dist_sq || !params) return 0u;
    size_t n = pos_floats_len / 4u;
    if (out_vis_len < n) n = out_vis_len;
    if (out_dist_len < n) n = out_dist_len;
    if (n == 0u || n > 0xFFFFFFFFu) return 0u;

    BroadphaseCullCtx ctx;
    ctx.pos_rad_xyzw = pos_rad_xyzw;
    ctx.out_visible = out_visible;
    ctx.out_dist_sq = out_dist_sq;
    ctx.params = *params;

    PoraJobPool *pool = (PoraJobPool *)(uintptr_t)pool_handle;
    pora_sync_lock(&pool->dispatch_lock);

    uint32_t processed = pora_jobs_parallel_for_locked(
        pool,
        (uint32_t)n,
        grain_size == 0u ? 256u : grain_size,
        kernel_broadphase_cull,
        &ctx
    );

    uint64_t h64 = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < processed; i++) {
        h64 = fnv64_mix(h64, (uint64_t)out_visible[i] | ((uint64_t)pora_f32_bits(out_dist_sq[i]) << 1u));
    }

    pool->last_stats.output_fnv64 = h64;
    if (out_stats) *out_stats = pool->last_stats;
    pora_sync_unlock(&pool->dispatch_lock);
    return processed;
}

void pora_jobs_report_speedup(
    uint32_t actors,
    uint32_t threads,
    uint64_t t1_us,
    uint64_t tn_us,
    uint32_t active_workers,
    uint64_t fnv64
) {
    double speedup = tn_us > 0u ? ((double)t1_us / (double)tn_us) : (double)t1_us;
    fprintf(
        stdout,
        "[pora_jobs] %u actors DualQuat+IK: 1T=%llu us, %uT=%llu us, speedup=%.2fx, active_workers=%u, fnv64=0x%016llx\n",
        (unsigned)actors,
        (unsigned long long)t1_us,
        (unsigned)threads,
        (unsigned long long)tn_us,
        speedup,
        (unsigned)active_workers,
        (unsigned long long)fnv64
    );
    fflush(stdout);
}
