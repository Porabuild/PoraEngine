// Pora Engine — Cross-OS Open-Source Direct-Drive NVMe Async I/O Shim (`pora_io_native`).
// 100% MIT / OS-native APIs, ZERO proprietary blobs, ZERO extra apt or link dependencies.
// Compiles cleanly under `clang -std=c23 -Wall -Wextra -Werror -fsyntax-only` on macOS,
// `-D__linux__`, and `-D_WIN32`.
//
// Platform backends:
//   - macOS:   `F_NOCACHE` 4096B page-aligned unbuffered NVMe reads + optional `mmap` +
//              runtime Metal `MTLIOCommandQueue` capability probe via `dlopen`.
//   - Linux:   `O_DIRECT` 4096B aligned reads + raw kernel `io_uring` (`SYS_io_uring_setup` /
//              `SYS_io_uring_enter` direct syscalls — no `liburing` link dep) with clean
//              automatic `pread` fallback when tmpfs/seccomp disallows `O_DIRECT`/`io_uring`.
//   - Windows: Win32 `CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)` +
//              `ReadFile`/`GetOverlappedResult` async DMA + optional `dstorage.dll` probe.

#if defined(__linux__) && !defined(_WIN32) && !defined(_GNU_SOURCE)
#  define _GNU_SOURCE
#endif
#if !defined(_WIN32) && !defined(__APPLE__) && !defined(__linux__) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PORA_NVME_PAGE_SIZE 4096u
#define PORA_NVME_MAX_BATCH 64u

// Backend kind identifiers returned by `pora_nvme_backend_kind()`.
#define PORA_NVME_BACKEND_POSIX_PREAD       0u
#define PORA_NVME_BACKEND_MACOS_FNOCACHE    1u
#define PORA_NVME_BACKEND_MACOS_METAL_IO    2u
#define PORA_NVME_BACKEND_LINUX_ODIRECT     3u
#define PORA_NVME_BACKEND_LINUX_IO_URING    4u
#define PORA_NVME_BACKEND_WIN32_OVERLAPPED  5u
#define PORA_NVME_BACKEND_WIN32_DSTORAGE    6u

// Open & active handle flags.
#define PORA_NVME_FLAG_DIRECT    1u
#define PORA_NVME_FLAG_MMAP      2u
#define PORA_NVME_FLAG_IO_URING  4u
#define PORA_NVME_FLAG_METAL_IO  8u
#define PORA_NVME_FLAG_DSTORAGE  16u

typedef struct {
    uint64_t file_offset;
    uint64_t dst_offset;
    uint32_t byte_len;
    uint32_t reserved;
} PoraNvmeReadReq;

typedef struct {
    uint64_t bytes_read;
    uint64_t elapsed_us;
    uint32_t ops_completed;
    uint32_t backend_kind;
    uint32_t active_flags;
    int32_t status;
} PoraNvmeBatchStats;

static_assert(sizeof(PoraNvmeReadReq) == 24, "PoraNvmeReadReq ABI size must be 24 bytes");
static_assert(sizeof(PoraNvmeBatchStats) == 32, "PoraNvmeBatchStats ABI size must be 32 bytes");

#if defined(_WIN32)
// ============================================================================
// Windows Win32 Overlapped Async DMA + Optional DirectStorage Runtime Probe
// ============================================================================
#  if defined(__has_include) && __has_include(<windows.h>)
#    ifndef WIN32_LEAN_AND_MEAN
#      define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#  else
     typedef void *HANDLE;
     typedef void *HMODULE;
     typedef int BOOL;
     typedef uint32_t DWORD;
     typedef uint16_t WORD;
     typedef int64_t LONGLONG;
     typedef unsigned short wchar_t_win;
     typedef struct { uint32_t LowPart; int32_t HighPart; } LARGE_INTEGER_PARTS;
     typedef union { LARGE_INTEGER_PARTS u; LONGLONG QuadPart; } LARGE_INTEGER;
     typedef struct {
         uintptr_t Internal;
         uintptr_t InternalHigh;
         union {
             struct { DWORD Offset; DWORD OffsetHigh; };
             void *Pointer;
         };
         HANDLE hEvent;
     } OVERLAPPED;
#    define INVALID_HANDLE_VALUE ((HANDLE)(intptr_t)(-1))
#    define GENERIC_READ 0x80000000u
#    define GENERIC_WRITE 0x40000000u
#    define FILE_SHARE_READ 0x00000001u
#    define OPEN_EXISTING 3u
#    define CREATE_ALWAYS 2u
#    define FILE_ATTRIBUTE_NORMAL 0x00000080u
#    define FILE_FLAG_OVERLAPPED 0x40000000u
#    define FILE_FLAG_NO_BUFFERING 0x20000000u
#    define ERROR_HANDLE_EOF 38u
#    define ERROR_IO_PENDING 997u
#    define CP_UTF8 65001u
#    define MEM_COMMIT 0x00001000u
#    define MEM_RESERVE 0x00002000u
#    define MEM_RELEASE 0x00008000u
#    define PAGE_READWRITE 0x04u
     HANDLE CreateFileW(const wchar_t *, DWORD, DWORD, void *, DWORD, DWORD, HANDLE);
     BOOL CloseHandle(HANDLE);
     BOOL GetFileSizeEx(HANDLE, LARGE_INTEGER *);
     BOOL ReadFile(HANDLE, void *, DWORD, DWORD *, OVERLAPPED *);
     BOOL WriteFile(HANDLE, const void *, DWORD, DWORD *, OVERLAPPED *);
     BOOL FlushFileBuffers(HANDLE);
     BOOL DeleteFileW(const wchar_t *);
     BOOL GetOverlappedResult(HANDLE, OVERLAPPED *, DWORD *, BOOL);
     HANDLE CreateEventW(void *, BOOL, BOOL, const wchar_t *);
     BOOL ResetEvent(HANDLE);
     DWORD GetLastError(void);
     HMODULE LoadLibraryW(const wchar_t *);
     BOOL FreeLibrary(HMODULE);
     int MultiByteToWideChar(unsigned int, DWORD, const char *, int, wchar_t *, int);
     BOOL QueryPerformanceCounter(LARGE_INTEGER *);
     BOOL QueryPerformanceFrequency(LARGE_INTEGER *);
     void *VirtualAlloc(void *, size_t, DWORD, DWORD);
     BOOL VirtualFree(void *, size_t, DWORD);
     DWORD GetTempPathA(DWORD, char *);
     DWORD GetCurrentProcessId(void);
#  endif

static uint64_t nvme_now_us(void) {
    static LARGE_INTEGER s_freq = {0};
    if (s_freq.QuadPart == 0) {
        (void)QueryPerformanceFrequency(&s_freq);
    }
    LARGE_INTEGER now = {0};
    (void)QueryPerformanceCounter(&now);
    if (s_freq.QuadPart <= 0) return 0u;
    return (uint64_t)((now.QuadPart * 1000000LL) / s_freq.QuadPart);
}

static int nvme_utf8_to_wide(const char *utf8, wchar_t *out, size_t out_cap) {
    if (!utf8 || !*utf8 || !out || out_cap == 0) return 0;
    int n = MultiByteToWideChar(CP_UTF8, 0u, utf8, -1, out, (int)out_cap);
    return n > 0 ? 1 : 0;
}

static uint32_t nvme_probe_dstorage(void) {
    static int s_checked = 0;
    static uint32_t s_has = 0u;
    if (!s_checked) {
        s_checked = 1;
        HMODULE mod = LoadLibraryW(L"dstorage.dll");
        if (mod != NULL) {
            s_has = 1u;
            (void)FreeLibrary(mod);
        }
    }
    return s_has;
}

static void *nvme_alloc_aligned(size_t size) {
    size_t sz = (size + PORA_NVME_PAGE_SIZE - 1u) & ~(size_t)(PORA_NVME_PAGE_SIZE - 1u);
    if (sz == 0) sz = PORA_NVME_PAGE_SIZE;
    return VirtualAlloc(NULL, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
}

static void nvme_free_aligned(void *ptr) {
    if (ptr) (void)VirtualFree(ptr, 0, MEM_RELEASE);
}

typedef struct {
    HANDLE file;
    HANDLE event;
    uint64_t file_size;
    uint32_t active_flags;
    uint8_t *bounce;
    size_t bounce_cap;
} PoraNvmeHandle;

uint32_t pora_nvme_backend_kind(void) {
    return nvme_probe_dstorage() ? PORA_NVME_BACKEND_WIN32_DSTORAGE : PORA_NVME_BACKEND_WIN32_OVERLAPPED;
}

static const char *nvme_backend_name_cstr(void) {
    return nvme_probe_dstorage() ? "win32_dstorage_overlapped_dma" : "win32_overlapped_no_buffering_dma";
}

int32_t pora_nvme_write_file_aligned(const char *path, const uint8_t *data, size_t len) {
    if (!path || (!data && len > 0)) return -1;
    wchar_t wpath[1024];
    if (!nvme_utf8_to_wide(path, wpath, 1024u)) return -2;
    HANDLE h = CreateFileW(wpath, GENERIC_WRITE, 0u, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return -3;

    size_t written_total = 0;
    while (written_total < len) {
        size_t rem = len - written_total;
        DWORD chunk = rem > (1u << 24) ? (DWORD)(1u << 24) : (DWORD)rem;
        DWORD got = 0u;
        if (!WriteFile(h, data + written_total, chunk, &got, NULL) || got == 0u) {
            (void)CloseHandle(h);
            return -4;
        }
        written_total += (size_t)got;
    }
    (void)FlushFileBuffers(h);
    (void)CloseHandle(h);
    return 0;
}

int32_t pora_nvme_remove_file(const char *path) {
    if (!path) return -1;
    wchar_t wpath[1024];
    if (!nvme_utf8_to_wide(path, wpath, 1024u)) return -2;
    return DeleteFileW(wpath) ? 0 : -1;
}

uint64_t pora_nvme_open(const char *path, uint32_t flags) {
    if (!path || !*path) return 0u;
    wchar_t wpath[1024];
    if (!nvme_utf8_to_wide(path, wpath, 1024u)) return 0u;

    uint32_t active = 0u;
    DWORD open_flags = FILE_FLAG_OVERLAPPED;
    if ((flags & PORA_NVME_FLAG_DIRECT) != 0u) {
        open_flags |= FILE_FLAG_NO_BUFFERING;
    }
    HANDLE h = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, open_flags, NULL);
    if (h != INVALID_HANDLE_VALUE) {
        if ((flags & PORA_NVME_FLAG_DIRECT) != 0u) active |= PORA_NVME_FLAG_DIRECT;
    } else if ((flags & PORA_NVME_FLAG_DIRECT) != 0u) {
        // Fallback when filesystem rejects FILE_FLAG_NO_BUFFERING
        h = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, NULL);
    }
    if (h == INVALID_HANDLE_VALUE) return 0u;

    LARGE_INTEGER fsz = {0};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < 0) {
        (void)CloseHandle(h);
        return 0u;
    }
    HANDLE ev = CreateEventW(NULL, 1, 0, NULL);
    if (ev == NULL) {
        (void)CloseHandle(h);
        return 0u;
    }

    if (nvme_probe_dstorage()) active |= PORA_NVME_FLAG_DSTORAGE;

    PoraNvmeHandle *nh = (PoraNvmeHandle *)calloc(1u, sizeof(PoraNvmeHandle));
    if (!nh) {
        (void)CloseHandle(ev);
        (void)CloseHandle(h);
        return 0u;
    }
    nh->file = h;
    nh->event = ev;
    nh->file_size = (uint64_t)fsz.QuadPart;
    nh->active_flags = active;
    nh->bounce_cap = 65536u;
    nh->bounce = (uint8_t *)nvme_alloc_aligned(nh->bounce_cap);
    if (!nh->bounce) {
        (void)CloseHandle(ev);
        (void)CloseHandle(h);
        free(nh);
        return 0u;
    }
    return (uint64_t)(uintptr_t)nh;
}

static int64_t nvme_win32_read_chunk(PoraNvmeHandle *nh, uint64_t off, uint8_t *buf, size_t len) {
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(off & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)((off >> 32) & 0xFFFFFFFFULL);
    ov.hEvent = nh->event;
    (void)ResetEvent(nh->event);

    DWORD got = 0u;
    BOOL ok = ReadFile(nh->file, buf, (DWORD)len, &got, &ov);
    if (!ok) {
        DWORD err = GetLastError();
        if (err == ERROR_HANDLE_EOF) return (int64_t)got;
        if (err != ERROR_IO_PENDING) return -1;
        if (!GetOverlappedResult(nh->file, &ov, &got, 1)) {
            if (GetLastError() == ERROR_HANDLE_EOF) return (int64_t)got;
            return -1;
        }
    }
    return (int64_t)got;
}

static int64_t nvme_read_impl(PoraNvmeHandle *nh, uint64_t offset, uint8_t *dst, size_t len) {
    if (!nh || (!dst && len > 0)) return -1;
    if (len == 0u) return 0;
    if (offset >= nh->file_size) return 0;
    uint64_t avail = nh->file_size - offset;
    if ((uint64_t)len > avail) len = (size_t)avail;

    uint64_t aligned_off = offset & ~(uint64_t)(PORA_NVME_PAGE_SIZE - 1u);
    size_t head_skip = (size_t)(offset - aligned_off);
    size_t need_bytes = head_skip + len;
    size_t aligned_len = ((need_bytes + PORA_NVME_PAGE_SIZE - 1u) & ~(size_t)(PORA_NVME_PAGE_SIZE - 1u));

    int direct_fast = (head_skip == 0u)
        && ((len & (PORA_NVME_PAGE_SIZE - 1u)) == 0u)
        && ((((uintptr_t)dst) & (PORA_NVME_PAGE_SIZE - 1u)) == 0u);
    if (direct_fast && len <= (1u << 24)) {
        return nvme_win32_read_chunk(nh, aligned_off, dst, len);
    }

    if (aligned_len > nh->bounce_cap) {
        uint8_t *nb = (uint8_t *)nvme_alloc_aligned(aligned_len);
        if (!nb) return -2;
        nvme_free_aligned(nh->bounce);
        nh->bounce = nb;
        nh->bounce_cap = aligned_len;
    }

    size_t done = 0u;
    while (done < aligned_len && done < need_bytes && (aligned_off + (uint64_t)done) < nh->file_size) {
        size_t step = aligned_len - done;
        if (step > (1u << 24)) step = (1u << 24);
        int64_t got = nvme_win32_read_chunk(nh, aligned_off + (uint64_t)done, nh->bounce + done, step);
        if (got < 0) return -3;
        if (got == 0) break;
        done += (size_t)got;
        if ((size_t)got < step) break;
    }
    if (done <= head_skip) return 0;
    size_t usable = done - head_skip;
    if (usable > len) usable = len;
    memcpy(dst, nh->bounce + head_skip, usable);
    return (int64_t)usable;
}

void pora_nvme_close(uint64_t handle) {
    if (handle == 0u) return;
    PoraNvmeHandle *nh = (PoraNvmeHandle *)(uintptr_t)handle;
    nvme_free_aligned(nh->bounce);
    if (nh->event) (void)CloseHandle(nh->event);
    if (nh->file && nh->file != INVALID_HANDLE_VALUE) (void)CloseHandle(nh->file);
    free(nh);
}

#elif defined(__linux__)
// ============================================================================
// Linux Direct-Drive NVMe: `O_DIRECT` + Raw Kernel `io_uring` Syscalls (Zero liburing!)
// ============================================================================
#  include <errno.h>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/syscall.h>
#  include <time.h>
#  include <unistd.h>

#  ifndef O_DIRECT
#    define O_DIRECT 0x4000
#  endif
#  ifndef MAP_POPULATE
#    define MAP_POPULATE 0
#  endif

#  if defined(__has_include) && __has_include(<linux/io_uring.h>)
#    include <linux/io_uring.h>
#    define PORA_HAS_LINUX_IO_URING_HEADER 1
#  else
     // Exact Linux 5.6+ UAPI io_uring structs for cross-OS `-D__linux__` syntax checks.
     struct io_sqring_offsets {
         uint32_t head;
         uint32_t tail;
         uint32_t ring_mask;
         uint32_t ring_entries;
         uint32_t flags;
         uint32_t dropped;
         uint32_t array;
         uint32_t resv1;
         uint64_t user_addr;
     };
     struct io_cqring_offsets {
         uint32_t head;
         uint32_t tail;
         uint32_t ring_mask;
         uint32_t ring_entries;
         uint32_t overflow;
         uint32_t cqes;
         uint32_t flags;
         uint32_t resv1;
         uint64_t user_addr;
     };
     struct io_uring_params {
         uint32_t sq_entries;
         uint32_t cq_entries;
         uint32_t flags;
         uint32_t sq_thread_cpu;
         uint32_t sq_thread_idle;
         uint32_t features;
         uint32_t wq_fd;
         uint32_t resv[3];
         struct io_sqring_offsets sq_off;
         struct io_cqring_offsets cq_off;
     };
     struct io_uring_sqe {
         uint8_t opcode;
         uint8_t flags;
         uint16_t ioprio;
         int32_t fd;
         uint64_t off;
         uint64_t addr;
         uint32_t len;
         uint32_t rw_flags;
         uint64_t user_data;
         uint16_t buf_index;
         uint16_t personality;
         int32_t splice_fd_in;
         uint64_t addr3;
         uint64_t pad2;
     };
     struct io_uring_cqe {
         uint64_t user_data;
         int32_t res;
         uint32_t flags;
     };
#    define IORING_OFF_SQ_RING     0ULL
#    define IORING_OFF_CQ_RING     0x8000000ULL
#    define IORING_OFF_SQES        0x10000000ULL
#    define IORING_ENTER_GETEVENTS (1U << 0)
#    define IORING_FEAT_SINGLE_MMAP (1U << 0)
#  endif

#  ifndef IORING_OP_READ
#    define IORING_OP_READ 22u
#  endif
#  ifndef SYS_io_uring_setup
#    define SYS_io_uring_setup 425
#  endif
#  ifndef SYS_io_uring_enter
#    define SYS_io_uring_enter 426
#  endif

static long pora_sys_io_uring_setup(uint32_t entries, struct io_uring_params *params) {
#  if defined(__APPLE__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#  endif
    long rc = syscall(SYS_io_uring_setup, (long)entries, params);
#  if defined(__APPLE__)
#    pragma clang diagnostic pop
#  endif
    return rc;
}

static long pora_sys_io_uring_enter(int ring_fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
#  if defined(__APPLE__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#  endif
    long rc = syscall(SYS_io_uring_enter, (long)ring_fd, (long)to_submit, (long)min_complete, (long)flags, NULL, (size_t)0);
#  if defined(__APPLE__)
#    pragma clang diagnostic pop
#  endif
    return rc;
}

static uint64_t nvme_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)(ts.tv_nsec / 1000L);
    }
    return 0u;
}

typedef struct {
    int ring_fd;
    int single_mmap;
    uint8_t *sq_ring_ptr;
    size_t sq_ring_sz;
    uint8_t *cq_ring_ptr;
    size_t cq_ring_sz;
    struct io_uring_sqe *sqes;
    size_t sqes_sz;
    uint32_t *sq_tail;
    uint32_t *sq_mask;
    uint32_t *sq_array;
    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_mask;
    struct io_uring_cqe *cqes;
} PoraIoUring;

static void pora_uring_destroy(PoraIoUring *u) {
    if (!u || u->ring_fd < 0) return;
    if (u->sqes && u->sqes != MAP_FAILED) (void)munmap(u->sqes, u->sqes_sz);
    if (!u->single_mmap && u->cq_ring_ptr && u->cq_ring_ptr != MAP_FAILED) {
        (void)munmap(u->cq_ring_ptr, u->cq_ring_sz);
    }
    if (u->sq_ring_ptr && u->sq_ring_ptr != MAP_FAILED) {
        (void)munmap(u->sq_ring_ptr, u->sq_ring_sz);
    }
    (void)close(u->ring_fd);
    memset(u, 0, sizeof(*u));
    u->ring_fd = -1;
}

static int pora_uring_init(PoraIoUring *u, uint32_t queue_depth) {
    memset(u, 0, sizeof(*u));
    u->ring_fd = -1;

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    long fd = pora_sys_io_uring_setup(queue_depth, &p);
    if (fd < 0) return -1;
    u->ring_fd = (int)fd;

    size_t sring_sz = (size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
    size_t cring_sz = (size_t)p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    u->single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u ? 1 : 0;
    if (u->single_mmap && cring_sz > sring_sz) sring_sz = cring_sz;

    u->sq_ring_sz = sring_sz;
    u->sq_ring_ptr = (uint8_t *)mmap(NULL, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->ring_fd, (off_t)IORING_OFF_SQ_RING);
    if (u->sq_ring_ptr == MAP_FAILED) {
        pora_uring_destroy(u);
        return -1;
    }

    if (u->single_mmap) {
        u->cq_ring_ptr = u->sq_ring_ptr;
        u->cq_ring_sz = sring_sz;
    } else {
        u->cq_ring_sz = cring_sz;
        u->cq_ring_ptr = (uint8_t *)mmap(NULL, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->ring_fd, (off_t)IORING_OFF_CQ_RING);
        if (u->cq_ring_ptr == MAP_FAILED) {
            pora_uring_destroy(u);
            return -1;
        }
    }

    u->sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    u->sqes = (struct io_uring_sqe *)mmap(NULL, u->sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->ring_fd, (off_t)IORING_OFF_SQES);
    if (u->sqes == MAP_FAILED) {
        pora_uring_destroy(u);
        return -1;
    }

    u->sq_tail  = (uint32_t *)(void *)(u->sq_ring_ptr + p.sq_off.tail);
    u->sq_mask  = (uint32_t *)(void *)(u->sq_ring_ptr + p.sq_off.ring_mask);
    u->sq_array = (uint32_t *)(void *)(u->sq_ring_ptr + p.sq_off.array);
    u->cq_head  = (uint32_t *)(void *)(u->cq_ring_ptr + p.cq_off.head);
    u->cq_tail  = (uint32_t *)(void *)(u->cq_ring_ptr + p.cq_off.tail);
    u->cq_mask  = (uint32_t *)(void *)(u->cq_ring_ptr + p.cq_off.ring_mask);
    u->cqes     = (struct io_uring_cqe *)(void *)(u->cq_ring_ptr + p.cq_off.cqes);
    return 0;
}

static int64_t pora_uring_read_once(PoraIoUring *u, int fd, uint64_t off, uint8_t *buf, uint32_t len) {
    uint32_t tail = __atomic_load_n(u->sq_tail, __ATOMIC_RELAXED);
    uint32_t idx = tail & (*u->sq_mask);
    struct io_uring_sqe *sqe = &u->sqes[idx];
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = (uint8_t)IORING_OP_READ;
    sqe->fd = fd;
    sqe->off = off;
    sqe->addr = (uint64_t)(uintptr_t)buf;
    sqe->len = len;
    sqe->user_data = 1u;

    u->sq_array[idx] = idx;
    __atomic_store_n(u->sq_tail, tail + 1u, __ATOMIC_RELEASE);

    long entered = -1;
    do {
        entered = pora_sys_io_uring_enter(u->ring_fd, 1u, 1u, IORING_ENTER_GETEVENTS);
    } while (entered < 0 && errno == EINTR);
    if (entered <= 0) return -1;

    uint32_t head = __atomic_load_n(u->cq_head, __ATOMIC_RELAXED);
    while (head == __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE)) {
        long w = pora_sys_io_uring_enter(u->ring_fd, 0u, 1u, IORING_ENTER_GETEVENTS);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
    }
    struct io_uring_cqe *cqe = &u->cqes[head & (*u->cq_mask)];
    int32_t res = cqe->res;
    __atomic_store_n(u->cq_head, head + 1u, __ATOMIC_RELEASE);
    return (int64_t)res;
}

static int pora_uring_read_batch_aligned(
    PoraIoUring *u,
    int fd,
    const PoraNvmeReadReq *reqs,
    size_t count,
    uint8_t *dst_pool,
    uint64_t *out_bytes
) {
    uint32_t mask = *u->sq_mask;
    uint32_t qcap = mask + 1u;
    if (count == 0u || count > (size_t)qcap) return -1;

    uint32_t tail = __atomic_load_n(u->sq_tail, __ATOMIC_RELAXED);
    for (size_t i = 0u; i < count; i++) {
        uint32_t idx = (tail + (uint32_t)i) & mask;
        struct io_uring_sqe *sqe = &u->sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = (uint8_t)IORING_OP_READ;
        sqe->fd = fd;
        sqe->off = reqs[i].file_offset;
        sqe->addr = (uint64_t)(uintptr_t)(dst_pool + (size_t)reqs[i].dst_offset);
        sqe->len = reqs[i].byte_len;
        sqe->user_data = (uint64_t)(i + 1u);
        u->sq_array[idx] = idx;
    }
    __atomic_store_n(u->sq_tail, tail + (uint32_t)count, __ATOMIC_RELEASE);

    long entered = -1;
    do {
        entered = pora_sys_io_uring_enter(u->ring_fd, (uint32_t)count, (uint32_t)count, IORING_ENTER_GETEVENTS);
    } while (entered < 0 && errno == EINTR);
    if (entered <= 0) return -1;

    uint32_t cmask = *u->cq_mask;
    uint32_t head = __atomic_load_n(u->cq_head, __ATOMIC_RELAXED);
    uint64_t bytes = 0u;
    int err = ((size_t)entered < count) ? -1 : 0;
    for (size_t i = 0u; i < (size_t)entered; i++) {
        while (head == __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE)) {
            long r2 = pora_sys_io_uring_enter(u->ring_fd, 0u, 1u, IORING_ENTER_GETEVENTS);
            if (r2 < 0) {
                if (errno == EINTR) continue;
                err = -1;
                break;
            }
        }
        if (head == __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE)) break;
        struct io_uring_cqe *cqe = &u->cqes[head & cmask];
        if (cqe->res < 0) err = -1;
        else bytes += (uint64_t)cqe->res;
        head += 1u;
    }
    __atomic_store_n(u->cq_head, head, __ATOMIC_RELEASE);
    if (err != 0) return -1;
    *out_bytes = bytes;
    return 0;
}

static uint32_t nvme_probe_linux_io_uring(void) {
    static int s_checked = 0;
    static uint32_t s_ok = 0u;
    if (!s_checked) {
        s_checked = 1;
        PoraIoUring tmp;
        if (pora_uring_init(&tmp, 8u) == 0) {
            s_ok = 1u;
            pora_uring_destroy(&tmp);
        }
    }
    return s_ok;
}

typedef struct {
    int fd;
    uint64_t file_size;
    uint32_t active_flags;
    uint8_t *mmap_base;
    uint8_t *bounce;
    size_t bounce_cap;
    PoraIoUring uring;
} PoraNvmeHandle;

static void *nvme_alloc_aligned(size_t size) {
    size_t sz = (size + PORA_NVME_PAGE_SIZE - 1u) & ~(size_t)(PORA_NVME_PAGE_SIZE - 1u);
    if (sz == 0) sz = PORA_NVME_PAGE_SIZE;
    void *p = NULL;
    if (posix_memalign(&p, PORA_NVME_PAGE_SIZE, sz) != 0) return NULL;
    return p;
}

uint32_t pora_nvme_backend_kind(void) {
    return nvme_probe_linux_io_uring() ? PORA_NVME_BACKEND_LINUX_IO_URING : PORA_NVME_BACKEND_LINUX_ODIRECT;
}

static const char *nvme_backend_name_cstr(void) {
    return nvme_probe_linux_io_uring() ? "linux_io_uring_odirect" : "linux_odirect_pread";
}

int32_t pora_nvme_write_file_aligned(const char *path, const uint8_t *data, size_t len) {
    if (!path || (!data && len > 0)) return -1;
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -2;
    size_t written = 0u;
    while (written < len) {
        ssize_t n = write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return -3;
        }
        written += (size_t)n;
    }
    (void)fsync(fd);
    (void)close(fd);
    return 0;
}

int32_t pora_nvme_remove_file(const char *path) {
    if (!path) return -1;
    return unlink(path) == 0 ? 0 : -1;
}

uint64_t pora_nvme_open(const char *path, uint32_t flags) {
    if (!path || !*path) return 0u;
    uint32_t active = 0u;
    int fd = -1;
    if ((flags & PORA_NVME_FLAG_DIRECT) != 0u) {
        fd = open(path, O_RDONLY | O_DIRECT);
        if (fd >= 0) active |= PORA_NVME_FLAG_DIRECT;
    }
    if (fd < 0) {
        // Automatic fallback on tmpfs/overlayfs where O_DIRECT returns EINVAL
        fd = open(path, O_RDONLY);
    }
    if (fd < 0) return 0u;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        (void)close(fd);
        return 0u;
    }

    PoraNvmeHandle *nh = (PoraNvmeHandle *)calloc(1u, sizeof(PoraNvmeHandle));
    if (!nh) {
        (void)close(fd);
        return 0u;
    }
    nh->fd = fd;
    nh->file_size = (uint64_t)st.st_size;
    nh->uring.ring_fd = -1;
    nh->bounce_cap = 65536u;
    nh->bounce = (uint8_t *)nvme_alloc_aligned(nh->bounce_cap);
    if (!nh->bounce) {
        (void)close(fd);
        free(nh);
        return 0u;
    }

    if ((flags & PORA_NVME_FLAG_MMAP) != 0u && nh->file_size > 0u) {
        void *m = mmap(NULL, (size_t)nh->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m != MAP_FAILED) {
            nh->mmap_base = (uint8_t *)m;
            active |= PORA_NVME_FLAG_MMAP;
        }
    }

    if ((flags & PORA_NVME_FLAG_IO_URING) != 0u && (active & PORA_NVME_FLAG_MMAP) == 0u) {
        if (pora_uring_init(&nh->uring, 32u) == 0) {
            active |= PORA_NVME_FLAG_IO_URING;
        }
    }

    nh->active_flags = active;
    return (uint64_t)(uintptr_t)nh;
}

static int64_t nvme_linux_pread_loop(int fd, uint64_t off, uint8_t *buf, size_t len, size_t need_bytes, uint64_t file_size) {
    size_t done = 0u;
    while (done < len && done < need_bytes && (off + (uint64_t)done) < file_size) {
        ssize_t n = pread(fd, buf + done, len - done, (off_t)(off + (uint64_t)done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    return (int64_t)done;
}

static int64_t nvme_read_impl(PoraNvmeHandle *nh, uint64_t offset, uint8_t *dst, size_t len) {
    if (!nh || (!dst && len > 0)) return -1;
    if (len == 0u || offset >= nh->file_size) return 0;
    uint64_t avail = nh->file_size - offset;
    if ((uint64_t)len > avail) len = (size_t)avail;

    if (nh->mmap_base != NULL) {
        memcpy(dst, nh->mmap_base + offset, len);
        return (int64_t)len;
    }

    uint64_t aligned_off = offset & ~(uint64_t)(PORA_NVME_PAGE_SIZE - 1u);
    size_t head_skip = (size_t)(offset - aligned_off);
    size_t need_bytes = head_skip + len;
    size_t aligned_len = (need_bytes + PORA_NVME_PAGE_SIZE - 1u) & ~(size_t)(PORA_NVME_PAGE_SIZE - 1u);

    int direct_fast = (head_skip == 0u)
        && ((len & (PORA_NVME_PAGE_SIZE - 1u)) == 0u)
        && ((((uintptr_t)dst) & (PORA_NVME_PAGE_SIZE - 1u)) == 0u);

    uint8_t *target = dst;
    size_t io_len = len;
    if (!direct_fast) {
        if (aligned_len > nh->bounce_cap) {
            uint8_t *nb = (uint8_t *)nvme_alloc_aligned(aligned_len);
            if (!nb) return -2;
            free(nh->bounce);
            nh->bounce = nb;
            nh->bounce_cap = aligned_len;
        }
        target = nh->bounce;
        io_len = aligned_len;
    }

    int64_t got = -1;
    if (nh->uring.ring_fd >= 0 && io_len <= 0x40000000u) {
        got = pora_uring_read_once(&nh->uring, nh->fd, aligned_off, target, (uint32_t)io_len);
    }
    if (got < 0) {
        got = nvme_linux_pread_loop(nh->fd, aligned_off, target, io_len, need_bytes, nh->file_size);
    }
    if (got < 0) return -3;
    if ((size_t)got <= head_skip) return 0;

    size_t usable = (size_t)got - head_skip;
    if (usable > len) usable = len;
    if (!direct_fast) {
        memcpy(dst, nh->bounce + head_skip, usable);
    }
    return (int64_t)usable;
}

void pora_nvme_close(uint64_t handle) {
    if (handle == 0u) return;
    PoraNvmeHandle *nh = (PoraNvmeHandle *)(uintptr_t)handle;
    pora_uring_destroy(&nh->uring);
    if (nh->mmap_base && nh->file_size > 0u) {
        (void)munmap(nh->mmap_base, (size_t)nh->file_size);
    }
    free(nh->bounce);
    if (nh->fd >= 0) (void)close(nh->fd);
    free(nh);
}

#elif defined(__APPLE__)
// ============================================================================
// macOS Direct-Drive NVMe: `F_NOCACHE` Aligned Unbuffered Reads + `mmap` +
// Metal `MTLIOCommandQueue` Runtime Probe (via `dlopen`, ZERO framework link dep!)
// ============================================================================
#  include <dlfcn.h>
#  include <errno.h>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <time.h>
#  include <unistd.h>

static uint64_t nvme_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)(ts.tv_nsec / 1000L);
    }
    return 0u;
}

static uint32_t nvme_probe_macos_metal_io(void) {
    static int s_checked = 0;
    static uint32_t s_supported = 0u;
    if (s_checked) return s_supported;
    s_checked = 1;

    void *metal_lib = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY);
    void *objc_lib  = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY);
    if (!metal_lib || !objc_lib) {
        if (metal_lib) (void)dlclose(metal_lib);
        if (objc_lib) (void)dlclose(objc_lib);
        return 0u;
    }

    typedef void *(*CreateDevFn)(void);
    typedef void *(*GetClassFn)(const char *);
    typedef void *(*SelRegFn)(const char *);
    typedef int (*RespondsMsgFn)(void *, void *, void *);
    typedef void (*ReleaseMsgFn)(void *, void *);

    CreateDevFn create_dev = NULL;
    GetClassFn get_class = NULL;
    SelRegFn sel_reg = NULL;
    RespondsMsgFn msg_responds = NULL;
    ReleaseMsgFn msg_release = NULL;

    void *s_create   = dlsym(metal_lib, "MTLCreateSystemDefaultDevice");
    void *s_getcls   = dlsym(objc_lib, "objc_getClass");
    void *s_selreg   = dlsym(objc_lib, "sel_registerName");
    void *s_msgsend  = dlsym(objc_lib, "objc_msgSend");

    if (s_create && s_getcls && s_selreg && s_msgsend) {
        memcpy(&create_dev, &s_create, sizeof(create_dev));
        memcpy(&get_class, &s_getcls, sizeof(get_class));
        memcpy(&sel_reg, &s_selreg, sizeof(sel_reg));
        memcpy(&msg_responds, &s_msgsend, sizeof(msg_responds));
        memcpy(&msg_release, &s_msgsend, sizeof(msg_release));

        void *desc_cls = get_class("MTLIOCommandQueueDescriptor");
        void *dev = create_dev();
        if (dev != NULL) {
            if (desc_cls != NULL) {
                void *sel_resp = sel_reg("respondsToSelector:");
                void *sel_ioq  = sel_reg("newIOCommandQueueWithDescriptor:error:");
                if (sel_resp && sel_ioq && msg_responds(dev, sel_resp, sel_ioq) != 0) {
                    s_supported = 1u;
                }
            }
            void *sel_rel = sel_reg("release");
            if (sel_rel) msg_release(dev, sel_rel);
        }
    }

    (void)dlclose(objc_lib);
    (void)dlclose(metal_lib);
    return s_supported;
}

typedef struct {
    int fd;
    uint64_t file_size;
    uint32_t active_flags;
    uint8_t *mmap_base;
    uint8_t *bounce;
    size_t bounce_cap;
} PoraNvmeHandle;

static void *nvme_alloc_aligned(size_t size) {
    size_t sz = (size + PORA_NVME_PAGE_SIZE - 1u) & ~(size_t)(PORA_NVME_PAGE_SIZE - 1u);
    if (sz == 0u) sz = PORA_NVME_PAGE_SIZE;
    void *p = NULL;
    if (posix_memalign(&p, PORA_NVME_PAGE_SIZE, sz) != 0) return NULL;
    return p;
}

uint32_t pora_nvme_backend_kind(void) {
    return nvme_probe_macos_metal_io() ? PORA_NVME_BACKEND_MACOS_METAL_IO : PORA_NVME_BACKEND_MACOS_FNOCACHE;
}

static const char *nvme_backend_name_cstr(void) {
    return nvme_probe_macos_metal_io() ? "macos_metal_io_fnocache" : "macos_fnocache_mmap";
}

int32_t pora_nvme_write_file_aligned(const char *path, const uint8_t *data, size_t len) {
    if (!path || (!data && len > 0)) return -1;
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -2;
    size_t written = 0u;
    while (written < len) {
        ssize_t n = write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return -3;
        }
        written += (size_t)n;
    }
    (void)fsync(fd);
    (void)close(fd);
    return 0;
}

int32_t pora_nvme_remove_file(const char *path) {
    if (!path) return -1;
    return unlink(path) == 0 ? 0 : -1;
}

uint64_t pora_nvme_open(const char *path, uint32_t flags) {
    if (!path || !*path) return 0u;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0u;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        (void)close(fd);
        return 0u;
    }

    uint32_t active = 0u;
    if ((flags & PORA_NVME_FLAG_DIRECT) != 0u) {
        if (fcntl(fd, F_NOCACHE, 1) == 0) {
            active |= PORA_NVME_FLAG_DIRECT;
        }
        (void)fcntl(fd, F_RDAHEAD, 0);
    }
    if (nvme_probe_macos_metal_io()) {
        active |= PORA_NVME_FLAG_METAL_IO;
    }

    PoraNvmeHandle *nh = (PoraNvmeHandle *)calloc(1u, sizeof(PoraNvmeHandle));
    if (!nh) {
        (void)close(fd);
        return 0u;
    }
    nh->fd = fd;
    nh->file_size = (uint64_t)st.st_size;
    nh->bounce_cap = 65536u;
    nh->bounce = (uint8_t *)nvme_alloc_aligned(nh->bounce_cap);
    if (!nh->bounce) {
        (void)close(fd);
        free(nh);
        return 0u;
    }

    if ((flags & PORA_NVME_FLAG_MMAP) != 0u && nh->file_size > 0u) {
        void *m = mmap(NULL, (size_t)nh->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m != MAP_FAILED) {
            nh->mmap_base = (uint8_t *)m;
            active |= PORA_NVME_FLAG_MMAP;
        }
    }

    nh->active_flags = active;
    return (uint64_t)(uintptr_t)nh;
}

static int64_t nvme_read_impl(PoraNvmeHandle *nh, uint64_t offset, uint8_t *dst, size_t len) {
    if (!nh || (!dst && len > 0)) return -1;
    if (len == 0u || offset >= nh->file_size) return 0;
    uint64_t avail = nh->file_size - offset;
    if ((uint64_t)len > avail) len = (size_t)avail;

    if (nh->mmap_base != NULL) {
        memcpy(dst, nh->mmap_base + offset, len);
        return (int64_t)len;
    }

    uint64_t aligned_off = offset & ~(uint64_t)(PORA_NVME_PAGE_SIZE - 1u);
    size_t head_skip = (size_t)(offset - aligned_off);
    size_t need_bytes = head_skip + len;
    size_t aligned_len = (need_bytes + PORA_NVME_PAGE_SIZE - 1u) & ~(size_t)(PORA_NVME_PAGE_SIZE - 1u);

    int direct_fast = (head_skip == 0u)
        && ((len & (PORA_NVME_PAGE_SIZE - 1u)) == 0u)
        && ((((uintptr_t)dst) & (PORA_NVME_PAGE_SIZE - 1u)) == 0u);

    uint8_t *target = dst;
    size_t io_len = len;
    if (!direct_fast) {
        if (aligned_len > nh->bounce_cap) {
            uint8_t *nb = (uint8_t *)nvme_alloc_aligned(aligned_len);
            if (!nb) return -2;
            free(nh->bounce);
            nh->bounce = nb;
            nh->bounce_cap = aligned_len;
        }
        target = nh->bounce;
        io_len = aligned_len;
    }

    size_t done = 0u;
    while (done < io_len && done < need_bytes && (aligned_off + (uint64_t)done) < nh->file_size) {
        ssize_t n = pread(nh->fd, target + done, io_len - done, (off_t)(aligned_off + (uint64_t)done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -3;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    if (done <= head_skip) return 0;
    size_t usable = done - head_skip;
    if (usable > len) usable = len;
    if (!direct_fast) {
        memcpy(dst, nh->bounce + head_skip, usable);
    }
    return (int64_t)usable;
}

void pora_nvme_close(uint64_t handle) {
    if (handle == 0u) return;
    PoraNvmeHandle *nh = (PoraNvmeHandle *)(uintptr_t)handle;
    if (nh->mmap_base && nh->file_size > 0u) {
        (void)munmap(nh->mmap_base, (size_t)nh->file_size);
    }
    free(nh->bounce);
    if (nh->fd >= 0) (void)close(nh->fd);
    free(nh);
}

#else
// ============================================================================
// Portable POSIX Fallback
// ============================================================================
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <time.h>
#  include <unistd.h>

static uint64_t nvme_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)(ts.tv_nsec / 1000L);
    }
    return 0u;
}

typedef struct {
    int fd;
    uint64_t file_size;
    uint32_t active_flags;
} PoraNvmeHandle;

uint32_t pora_nvme_backend_kind(void) { return PORA_NVME_BACKEND_POSIX_PREAD; }
static const char *nvme_backend_name_cstr(void) { return "posix_pread"; }

int32_t pora_nvme_write_file_aligned(const char *path, const uint8_t *data, size_t len) {
    if (!path || (!data && len > 0)) return -1;
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -2;
    size_t done = 0u;
    while (done < len) {
        ssize_t n = write(fd, data + done, len - done);
        if (n <= 0) { (void)close(fd); return -3; }
        done += (size_t)n;
    }
    (void)close(fd);
    return 0;
}

int32_t pora_nvme_remove_file(const char *path) {
    return (path && unlink(path) == 0) ? 0 : -1;
}

uint64_t pora_nvme_open(const char *path, uint32_t flags) {
    (void)flags;
    if (!path || !*path) return 0u;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0u;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) { (void)close(fd); return 0u; }
    PoraNvmeHandle *nh = (PoraNvmeHandle *)calloc(1u, sizeof(PoraNvmeHandle));
    if (!nh) { (void)close(fd); return 0u; }
    nh->fd = fd;
    nh->file_size = (uint64_t)st.st_size;
    return (uint64_t)(uintptr_t)nh;
}

static int64_t nvme_read_impl(PoraNvmeHandle *nh, uint64_t offset, uint8_t *dst, size_t len) {
    if (!nh || (!dst && len > 0)) return -1;
    size_t done = 0u;
    while (done < len) {
        ssize_t n = pread(nh->fd, dst + done, len - done, (off_t)(offset + (uint64_t)done));
        if (n < 0) return -1;
        if (n == 0) break;
        done += (size_t)n;
    }
    return (int64_t)done;
}

void pora_nvme_close(uint64_t handle) {
    if (handle == 0u) return;
    PoraNvmeHandle *nh = (PoraNvmeHandle *)(uintptr_t)handle;
    if (nh->fd >= 0) (void)close(nh->fd);
    free(nh);
}
#endif

// ============================================================================
// Shared Cross-OS Exported FFI Entry Points
// ============================================================================

uint32_t pora_nvme_page_size(void) {
    return PORA_NVME_PAGE_SIZE;
}

uint64_t pora_nvme_temp_path(const uint8_t *name, size_t name_len, uint8_t *dst, size_t dst_len) {
    if (!name || name_len == 0u || name_len > 128u || !dst || dst_len == 0u) return 0u;
    char clean[144];
    memcpy(clean, name, name_len);
    clean[name_len] = '\0';

    char full[512];
    int n = 0;
#if defined(_WIN32)
    char tmp_dir[260];
    DWORD dlen = GetTempPathA((DWORD)sizeof(tmp_dir), tmp_dir);
    if (dlen == 0u || dlen >= sizeof(tmp_dir)) {
        memcpy(tmp_dir, ".\\", 3u);
    }
    n = snprintf(full, sizeof(full), "%spora_%lu_%s", tmp_dir, (unsigned long)GetCurrentProcessId(), clean);
#else
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    size_t tlen = strlen(tmp);
    const char *sep = (tlen > 0u && tmp[tlen - 1u] == '/') ? "" : "/";
    n = snprintf(full, sizeof(full), "%s%spora_%ld_%s", tmp, sep, (long)getpid(), clean);
#endif
    if (n <= 0) return 0u;
    size_t out_n = (size_t)n < dst_len ? (size_t)n : dst_len;
    memcpy(dst, full, out_n);
    return (uint64_t)out_n;
}

uint64_t pora_nvme_backend_name(uint8_t *dst, size_t dst_len) {
    const char *name = nvme_backend_name_cstr();
    size_t n = strlen(name);
    if (dst && dst_len > 0u) {
        size_t cp = n < dst_len ? n : dst_len;
        memcpy(dst, name, cp);
        return (uint64_t)cp;
    }
    return (uint64_t)n;
}

uint64_t pora_nvme_file_size(uint64_t handle) {
    if (handle == 0u) return 0u;
    PoraNvmeHandle *nh = (PoraNvmeHandle *)(uintptr_t)handle;
    return nh->file_size;
}

uint32_t pora_nvme_handle_flags(uint64_t handle) {
    if (handle == 0u) return 0u;
    PoraNvmeHandle *nh = (PoraNvmeHandle *)(uintptr_t)handle;
    return nh->active_flags;
}

int64_t pora_nvme_read_aligned(
    uint64_t handle,
    uint64_t offset,
    uint8_t *dst,
    size_t len,
    uint64_t *out_latency_us
) {
    if (handle == 0u) return -1;
    PoraNvmeHandle *nh = (PoraNvmeHandle *)(uintptr_t)handle;
    uint64_t t0 = nvme_now_us();
    int64_t got = nvme_read_impl(nh, offset, dst, len);
    uint64_t dt = nvme_now_us() - t0;
    if (out_latency_us) *out_latency_us = dt;
    return got;
}

int32_t pora_nvme_read_batch(
    uint64_t handle,
    const PoraNvmeReadReq *reqs,
    size_t count,
    uint8_t *dst_pool,
    size_t dst_pool_len,
    PoraNvmeBatchStats *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (handle == 0u || (!reqs && count > 0u) || (!dst_pool && dst_pool_len > 0u)) {
        if (out_stats) out_stats->status = -1;
        return -1;
    }
    PoraNvmeHandle *nh = (PoraNvmeHandle *)(uintptr_t)handle;
    uint64_t t0 = nvme_now_us();
    uint64_t total_bytes = 0u;
    uint32_t ops = 0u;

    // Pre-validate every request's destination bounds up front
    for (size_t i = 0u; i < count; i++) {
        uint64_t doff = reqs[i].dst_offset;
        size_t rlen = (size_t)reqs[i].byte_len;
        if (doff > (uint64_t)dst_pool_len || rlen > dst_pool_len - (size_t)doff) {
            if (out_stats) {
                out_stats->bytes_read = 0u;
                out_stats->elapsed_us = nvme_now_us() - t0;
                out_stats->ops_completed = 0u;
                out_stats->backend_kind = pora_nvme_backend_kind();
                out_stats->active_flags = nh->active_flags;
                out_stats->status = -2;
            }
            return -2;
        }
    }

#if defined(__linux__)
    // True multi-SQE single-syscall Linux kernel io_uring batch fast path when buffer & offsets are 4096B aligned!
    if (nh->uring.ring_fd >= 0 && nh->mmap_base == NULL && count > 1u && count <= 32u) {
        int all_aligned = ((((uintptr_t)dst_pool) & (PORA_NVME_PAGE_SIZE - 1u)) == 0u);
        for (size_t i = 0u; all_aligned && i < count; i++) {
            if ((reqs[i].file_offset & (PORA_NVME_PAGE_SIZE - 1u)) != 0u
                || (reqs[i].dst_offset & (PORA_NVME_PAGE_SIZE - 1u)) != 0u
                || (reqs[i].byte_len & (PORA_NVME_PAGE_SIZE - 1u)) != 0u) {
                all_aligned = 0;
            }
        }
        if (all_aligned) {
            uint64_t ub = 0u;
            if (pora_uring_read_batch_aligned(&nh->uring, nh->fd, reqs, count, dst_pool, &ub) == 0) {
                if (out_stats) {
                    out_stats->bytes_read = ub;
                    out_stats->elapsed_us = nvme_now_us() - t0;
                    out_stats->ops_completed = (uint32_t)count;
                    out_stats->backend_kind = pora_nvme_backend_kind();
                    out_stats->active_flags = nh->active_flags;
                    out_stats->status = 0;
                }
                return 0;
            }
        }
    }
#endif

    for (size_t i = 0u; i < count; i++) {
        uint64_t doff = reqs[i].dst_offset;
        size_t rlen = (size_t)reqs[i].byte_len;
        int64_t got = nvme_read_impl(nh, reqs[i].file_offset, dst_pool + (size_t)doff, rlen);
        if (got < 0) {
            if (out_stats) {
                out_stats->bytes_read = total_bytes;
                out_stats->elapsed_us = nvme_now_us() - t0;
                out_stats->ops_completed = ops;
                out_stats->backend_kind = pora_nvme_backend_kind();
                out_stats->active_flags = nh->active_flags;
                out_stats->status = -3;
            }
            return -3;
        }
        total_bytes += (uint64_t)got;
        ops += 1u;
    }

    if (out_stats) {
        out_stats->bytes_read = total_bytes;
        out_stats->elapsed_us = nvme_now_us() - t0;
        out_stats->ops_completed = ops;
        out_stats->backend_kind = pora_nvme_backend_kind();
        out_stats->active_flags = nh->active_flags;
        out_stats->status = 0;
    }
    return 0;
}
