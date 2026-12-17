#ifndef __APPLE__
#define _GNU_SOURCE
#endif
#define _FILE_OFFSET_BITS 64
#include <lean/lean.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif
#if defined(__ARM_FEATURE_DOTPROD) || (defined(__linux__) && defined(HWCAP_ASIMDDP) && \
    (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)))
#define LINFER_ARM_DOT 1
static int g_use_dot;
#if defined(HWCAP2_I8MM) && defined(AT_HWCAP2) && \
    ((defined(__clang__) && __clang_major__ >= 15) || (!defined(__clang__) && __GNUC__ >= 12))
#define LINFER_ARM_I8MM 1
static int g_use_i8mm;
#endif
#endif
#endif

#define LINFER_PAGE 4096u
#define LINFER_MAX_READ (1u << 20)
#define LINFER_MAX_BANKS 32u
#define LINFER_MAX_THREADS 16u

static lean_obj_res linfer_err(const char *what, int e) {
    char msg[128];
    snprintf(msg, sizeof msg, "linfer_host_shim: %s (errno %d)", what, e);
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

/* Apply the same cache policy to pack output, metadata and bank reads. */
static int open_uncached(const char *path, int flags) {
#if defined(__linux__) && defined(O_DIRECT)
    return open(path, flags | O_DIRECT | O_CLOEXEC, 0600);
#elif defined(__APPLE__)
    int fd = open(path, flags | O_CLOEXEC, 0600);
    if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) == -1) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }
    return fd;
#else
    (void)path;
    (void)flags;
    errno = ENOTSUP;
    return -1;
#endif
}

LEAN_EXPORT lean_obj_res linfer_odirect_open(b_lean_obj_arg path) {
    if (strlen(lean_string_cstr(path)) + 1 != lean_string_size(path))
        return linfer_err("path contains a NUL byte", EINVAL);
    int fd = open_uncached(lean_string_cstr(path), O_RDONLY);
    if (fd < 0) return linfer_err("uncached open failed", errno);
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)fd));
}

LEAN_EXPORT lean_obj_res linfer_odirect_size(uint32_t fd) {
    struct stat st;
    if (fstat((int)fd, &st) != 0) return linfer_err("fstat failed", errno);
    if (st.st_size < 0) return linfer_err("negative file size", EINVAL);
    return lean_io_result_mk_ok(lean_box_uint64((uint64_t)st.st_size));
}

LEAN_EXPORT lean_obj_res linfer_odirect_pread(uint32_t fd, uint64_t off, size_t len) {
    if (len == 0 || len > LINFER_MAX_READ || len % LINFER_PAGE != 0 || off % LINFER_PAGE != 0)
        return linfer_err("misaligned or oversized O_DIRECT read", EINVAL);
    if (off > (uint64_t)INT64_MAX - len) return linfer_err("offset overflow", EOVERFLOW);
    void *bounce = NULL;
    int rc = posix_memalign(&bounce, LINFER_PAGE, len);
    if (rc != 0) return linfer_err("posix_memalign failed", rc);
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread((int)fd, (char *)bounce + done, len - done, (off_t)(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { int e = errno; free(bounce); return linfer_err("pread failed", e); }
        if (n == 0) { free(bounce); return linfer_err("short read (EOF)", EIO); }
        done += (size_t)n;
    }
    lean_object *ba = lean_alloc_sarray(1, len, len);
    memcpy(lean_sarray_cptr(ba), bounce, len);
    free(bounce);
    return lean_io_result_mk_ok(ba);
}

LEAN_EXPORT lean_obj_res linfer_odirect_open_rw(b_lean_obj_arg path) {
    const char *s = lean_string_cstr(path);
    size_t n = strlen(s);
    if (n == 0) return linfer_err("empty path", EINVAL);
    if (n + 1 != lean_string_size(path))
        return linfer_err("path contains a NUL byte", EINVAL);
    int fd = open_uncached(s, O_RDWR | O_CREAT);
    if (fd < 0) return linfer_err("uncached open failed", errno);
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)fd));
}

LEAN_EXPORT lean_obj_res linfer_odirect_pwrite(uint32_t fd, uint64_t off, b_lean_obj_arg data) {
    if (!lean_is_sarray(data)) return linfer_err("pwrite data is not a ByteArray", EINVAL);
    size_t len = lean_sarray_size(data);
    if (len == 0 || len % LINFER_PAGE != 0 || off % LINFER_PAGE != 0)
        return linfer_err("misaligned or empty O_DIRECT write", EINVAL);
    if (off > (uint64_t)INT64_MAX - len) return linfer_err("offset overflow", EOVERFLOW);
    void *bounce = NULL;
    int rc = posix_memalign(&bounce, LINFER_PAGE, len);
    if (rc != 0) return linfer_err("posix_memalign failed", rc);
    memcpy(bounce, lean_sarray_cptr(data), len);
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite((int)fd, (char *)bounce + done, len - done, (off_t)(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { int e = errno; free(bounce); return linfer_err("pwrite failed", e); }
        if (n == 0) { free(bounce); return linfer_err("short write", EIO); }
        done += (size_t)n;
    }
    free(bounce);
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_odirect_close(uint32_t fd) {
    if (close((int)fd) != 0) return linfer_err("close failed", errno);
    return lean_io_result_mk_ok(lean_box(0));
}

/* === Persistent Host POSIX Worker Pool (zero per-call thread creation) === */
typedef void (*linfer_par_fn)(const void *ctx, uint32_t tid, uint32_t nth);
static pthread_mutex_t g_par_call_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_par_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_par_work_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_par_io_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_par_done_cv = PTHREAD_COND_INITIALIZER;
static pthread_t g_par_tids[LINFER_MAX_THREADS];
static uint32_t g_par_init, g_par_workers, g_par_cpu_workers, g_par_ready;
static uint32_t g_par_gen, g_par_io_gen, g_par_rem, g_par_active_nth;
static linfer_par_fn g_par_fn;
static const void *g_par_ctx;

static void *par_worker_loop(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    pthread_mutex_lock(&g_par_mu);
    int is_io = tid > g_par_cpu_workers;
    uint32_t seen = 0u;
    if (++g_par_ready == g_par_workers) pthread_cond_signal(&g_par_done_cv);
    for (;;) {
        if (is_io) {
            while (g_par_io_gen == seen) pthread_cond_wait(&g_par_io_cv, &g_par_mu);
            seen = g_par_io_gen;
        } else {
            while (g_par_gen == seen) pthread_cond_wait(&g_par_work_cv, &g_par_mu);
            seen = g_par_gen;
        }
        uint32_t nth = g_par_active_nth;
        linfer_par_fn fn = g_par_fn;
        const void *ctx = g_par_ctx;
        pthread_mutex_unlock(&g_par_mu);
        if (tid < nth && fn) fn(ctx, tid, nth);
        pthread_mutex_lock(&g_par_mu);
        if (--g_par_rem == 0u) pthread_cond_signal(&g_par_done_cv);
    }
    return NULL;
}

static uint32_t par_hw_threads(void) {
    long n = 0;
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) n = CPU_COUNT(&set);
#endif
    if (n < 1) n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 1) return 1u;
    return (n > (long)LINFER_MAX_THREADS) ? LINFER_MAX_THREADS : (uint32_t)n;
}

static void par_run_ext(uint32_t want_nth, int allow_io, linfer_par_fn fn, const void *ctx) {
    uint32_t cpu_hw = par_hw_threads();
    uint32_t cap = allow_io ? LINFER_MAX_THREADS : cpu_hw;
    if (want_nth <= 1u || cap <= 1u) { fn(ctx, 0u, 1u); return; }
    if (want_nth > cap) want_nth = cap;
    pthread_mutex_lock(&g_par_call_mu);
    pthread_mutex_lock(&g_par_mu);
    if (!g_par_init) {
        g_par_cpu_workers = (cpu_hw > 1u) ? (cpu_hw - 1u) : 0u;
        uint32_t spawned = 0u;
        for (uint32_t t = 1u; t < LINFER_MAX_THREADS; t++) {
            if (pthread_create(&g_par_tids[t], NULL, par_worker_loop, (void *)(uintptr_t)(spawned + 1u)) == 0)
                spawned++;
            else break;
        }
        g_par_workers = spawned;
        if (g_par_cpu_workers > spawned) g_par_cpu_workers = spawned;
        while (g_par_ready < spawned) pthread_cond_wait(&g_par_done_cv, &g_par_mu);
        g_par_init = 1u;
    }
    uint32_t avail = allow_io ? (g_par_workers + 1u) : (g_par_cpu_workers + 1u);
    uint32_t nth = (want_nth <= avail) ? want_nth : avail;
    if (nth <= 1u) {
        pthread_mutex_unlock(&g_par_mu);
        pthread_mutex_unlock(&g_par_call_mu);
        fn(ctx, 0u, 1u);
        return;
    }
    int wake_io = nth > g_par_cpu_workers + 1u;
    g_par_fn = fn;
    g_par_ctx = ctx;
    g_par_active_nth = nth;
    g_par_rem = wake_io ? g_par_workers : g_par_cpu_workers;
    if (g_par_cpu_workers > 0u) {
        g_par_gen++;
        pthread_cond_broadcast(&g_par_work_cv);
    }
    if (wake_io) {
        g_par_io_gen++;
        pthread_cond_broadcast(&g_par_io_cv);
    }
    pthread_mutex_unlock(&g_par_mu);
    fn(ctx, 0u, nth);
    pthread_mutex_lock(&g_par_mu);
    while (g_par_rem > 0u) pthread_cond_wait(&g_par_done_cv, &g_par_mu);
    pthread_mutex_unlock(&g_par_mu);
    pthread_mutex_unlock(&g_par_call_mu);
}

static void par_run(uint32_t want_nth, linfer_par_fn fn, const void *ctx) {
    par_run_ext(want_nth, 0, fn, ctx);
}

/* === Host FastRPC: dlopen("libcdsprpc.so") === */
#include "linfer_bridge.h"
typedef int (*cdsp_session_fn)(uint32_t, void *, uint32_t);
typedef int (*cdsp_open_fn)(const char *, uint64_t *);
typedef int (*cdsp_close_fn)(uint64_t);
typedef void (*rpcmem_init_fn)(void);
typedef void *(*rpcmem_alloc_fn)(int, uint32_t, int);
typedef void (*rpcmem_free_fn)(void *);
_Static_assert(sizeof(void *) == 8 && sizeof(size_t) == 8, "64-bit host required");
static pthread_mutex_t g_cdsp_mu = PTHREAD_MUTEX_INITIALIZER;
static void *g_cdsp;
static cdsp_session_fn g_session; static cdsp_open_fn g_open;
static cdsp_invoke_fn g_invoke; static cdsp_close_fn g_close;
static rpcmem_alloc_fn g_rpcmem_alloc; static rpcmem_free_fn g_rpcmem_free;

static pthread_mutex_t rpc_mu = PTHREAD_MUTEX_INITIALIZER;
static const char *bridge_path;
#if defined(__GLIBC__) && defined(__linux__)
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
extern char **environ;
static int bridge_sock = -1;
static pid_t bridge_pid;
static uint64_t bridge_handle;
static uint8_t *maps[BR_SLOTS];
static uint32_t lengths[BR_SLOTS];

/* rpc_mu serializes allocation, invocation, release and session teardown. */
static void bridge_stop(void) {
    if (bridge_sock >= 0) close(bridge_sock);
    bridge_sock = -1;
    if (bridge_pid > 0) {
        while (waitpid(bridge_pid, NULL, 0) < 0 && errno == EINTR) {}
        bridge_pid = 0;
    }
    bridge_handle = 0;
}

static int exchange(BridgeMsg *m, int *out_fd) {
    uint32_t op = m->op, slot = m->slot;
    m->handle = bridge_handle;
    ssize_t n;
    do n = send(bridge_sock, m, sizeof(*m), MSG_NOSIGNAL); while (n < 0 && errno == EINTR);
    if (n != sizeof(*m)) return -EPIPE;
    struct iovec io = {m, sizeof(*m)};
    union { struct cmsghdr align; char data[CMSG_SPACE(sizeof(int))]; } buf;
    struct msghdr hdr = {.msg_iov = &io, .msg_iovlen = 1,
                         .msg_control = buf.data, .msg_controllen = sizeof(buf)};
    do n = recvmsg(bridge_sock, &hdr, MSG_CMSG_CLOEXEC); while (n < 0 && errno == EINTR);
    if (n <= 0) return -EPIPE;
    int fd = -1, bad = hdr.msg_flags & (MSG_TRUNC | MSG_CTRUNC);
    for (struct cmsghdr *c = CMSG_FIRSTHDR(&hdr); c; c = CMSG_NXTHDR(&hdr, c)) {
        if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) { bad = 1; continue; }
        if (c->cmsg_len < CMSG_LEN(0) ||
            c->cmsg_len > (size_t)(buf.data + hdr.msg_controllen - (char *)c)) { bad = 1; break; }
        size_t count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        for (size_t j = 0; j < count; ++j) {
            int got;
            memcpy(&got, CMSG_DATA(c) + j * sizeof(int), sizeof(int));
            if (fd >= 0) { close(got); bad = 1; } else fd = got;
        }
    }
    if (bad || n != sizeof(*m) || op != m->op || slot != m->slot ||
        (op != BR_OPEN && m->handle != bridge_handle) ||
        ((fd >= 0) != (out_fd && !m->rc))) {
        if (fd >= 0) close(fd);
        return -EPROTO;
    }
    if (out_fd) *out_fd = fd;
    return m->rc;
}

static int bridge_open(const char *uri, uint64_t *h) {
    BridgeMsg m = {.op = BR_OPEN};
    if (strlen(uri) >= sizeof(m.uri)) return -EINVAL;
    strcpy(m.uri, uri);
    pthread_mutex_lock(&rpc_mu);
    int pair[2], rc = -EBUSY;
    if (bridge_sock >= 0) goto done;
    if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair)) { rc = -errno; goto done; }
    posix_spawn_file_actions_t actions;
    rc = posix_spawn_file_actions_init(&actions);
    if (!rc) {
        rc = posix_spawn_file_actions_adddup2(&actions, pair[1], 3);
        int (*close_from)(posix_spawn_file_actions_t *, int) =
            dlsym(RTLD_DEFAULT, "posix_spawn_file_actions_addclosefrom_np");
        if (!rc) rc = close_from ? close_from(&actions, 4) : ENOSYS;
        char *args[] = {"/system/bin/linker64", (char *)bridge_path, NULL};
        pid_t pid;
        if (!rc) rc = posix_spawn(&pid, args[0], &actions, NULL, args, environ);
        if (!rc) bridge_pid = pid;
        posix_spawn_file_actions_destroy(&actions);
    }
    close(pair[1]);
    if (rc) { close(pair[0]); goto done; }
    bridge_sock = pair[0];
    rc = exchange(&m, NULL);
    if (!rc && !m.handle) rc = -EPROTO;
    if (rc) bridge_stop();
    else *h = bridge_handle = m.handle;
done:
    pthread_mutex_unlock(&rpc_mu);
    return rc;
}

static int bridge_close(uint64_t h) {
    pthread_mutex_lock(&rpc_mu);
    int rc = -EINVAL;
    if (h && h == bridge_handle) {
        for (unsigned i = 0; i < BR_SLOTS; ++i)
            if (maps[i]) { rc = -EBUSY; goto done; }
        BridgeMsg m = {.op = BR_CLOSE};
        rc = exchange(&m, NULL);
        bridge_stop();
    }
done:
    pthread_mutex_unlock(&rpc_mu);
    return rc;
}

static int bridge_invoke(uint64_t h, uint32_t sc, cdsp_arg *a) {
    pthread_mutex_lock(&rpc_mu);
    int rc = -EINVAL;
    if (h && h == bridge_handle && sc == 0x100u) {
        BridgeMsg m = {.op = BR_PROBE};
        rc = exchange(&m, NULL);
        if (!rc) memcpy(a[0].buf.pv, m.probe, sizeof(m.probe));
    }
    pthread_mutex_unlock(&rpc_mu);
    return rc;
}

static void *bridge_alloc(int heap, uint32_t flags, int bytes) {
    (void)heap; (void)flags;
    pthread_mutex_lock(&rpc_mu);
    void *ptr = NULL;
    for (unsigned i = 0; i < BR_SLOTS && bridge_handle; ++i) {
        if (maps[i]) continue;
        BridgeMsg m = {.op = BR_ALLOC, .slot = i, .bytes = bytes};
        int fd;
        if (exchange(&m, &fd)) break;
        void *base = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (base == MAP_FAILED) {
            m.op = BR_FREE;
            exchange(&m, NULL);
        } else {
            ptr = maps[i] = base;
            lengths[i] = bytes;
        }
        break;
    }
    pthread_mutex_unlock(&rpc_mu);
    return ptr;
}

static void bridge_free(void *ptr) {
    pthread_mutex_lock(&rpc_mu);
    for (unsigned i = 0; i < BR_SLOTS; ++i) {
        if (maps[i] != ptr) continue;
        munmap(ptr, lengths[i]);
        maps[i] = NULL;
        BridgeMsg m = {.op = BR_FREE, .slot = i};
        exchange(&m, NULL);
        break;
    }
    pthread_mutex_unlock(&rpc_mu);
}
#endif

/* One preposted Method 2 command per strip. The DSP acknowledges before return. */
static int rpc_strip(uint64_t h, uint8_t *weights, uint32_t aligned_bytes, uint32_t off,
                     const uint32_t meta[4], uint32_t batch, uint32_t cols, uint32_t rows,
                     uint32_t copy_rows, const float *x, float *y) {
    if (!batch || batch > 8 || !cols || cols > meta[2] || !copy_rows ||
        copy_rows > rows || copy_rows > meta[1] ||
        meta[1] > BR_VECTOR / sizeof(float) / batch ||
        meta[2] > BR_VECTOR / sizeof(float) / batch) return -EINVAL;
    uint8_t *base = weights - BR_CTRL;
    DoorbellState *db = (DoorbellState *)base;
    pthread_mutex_lock(&rpc_mu);
    uint32_t seq = db->done_seq + 1;
    db->magic = 0x4C494E46u;
    db->cmd = batch == 1 ? 1 : 2;
    db->pad[0] = batch; db->pad[1] = 0;
    db->fmt = meta[0]; db->rows = meta[1]; db->cols = meta[2]; db->had_block = meta[3];
    db->w_off = off; db->x_off = aligned_bytes; db->y_off = aligned_bytes + BR_VECTOR;
    for (uint32_t m = 0; m < batch; ++m) {
        uint8_t *dst = weights + aligned_bytes + m * meta[2] * sizeof(float);
        memcpy(dst, x + (size_t)m * cols, cols * sizeof(float));
        memset(dst + cols * sizeof(float), 0, (meta[2] - cols) * sizeof(float));
    }
    __atomic_store_n(&db->seq, seq, __ATOMIC_RELEASE);
    int rc = -EINVAL;
#if defined(__GLIBC__) && defined(__linux__)
    if (bridge_path) {
        for (unsigned i = 0; i < BR_SLOTS; ++i) {
            if (maps[i] != base || h != bridge_handle) continue;
            BridgeMsg m = {.op = BR_STEP, .slot = i};
            rc = exchange(&m, NULL);
            break;
        }
    } else
#endif
    rc = bridge_step(g_invoke, h, base, aligned_bytes + BR_EXTRA);
    if (!rc && __atomic_load_n(&db->done_seq, __ATOMIC_ACQUIRE) != seq) rc = -EIO;
    if (!rc) rc = (int)db->rc;
    if (!rc) {
        for (uint32_t m = 0; m < batch; ++m) {
            const uint8_t *src = weights + aligned_bytes + BR_VECTOR + m * meta[1] * sizeof(float);
            memcpy(y + (size_t)m * rows, src, copy_rows * sizeof(float));
        }
    }
    pthread_mutex_unlock(&rpc_mu);
    return rc;
}

/* Caller holds a bank lease and checked the full weight and activation spans.
   Keep the existing rpcmem layout, including both 256 KiB vector windows. */
static int rpc_projection(uint64_t h, uint8_t *weights, uint32_t aligned_bytes, uint32_t offset,
                          uint32_t fmt, uint32_t had, uint32_t tokens, uint32_t rows, uint32_t cols,
                          uint32_t max_batch, const float *x, float *y) {
    if (!tokens || tokens > 4096u || !rows || rows > 300000u || !cols || cols > 65536u ||
        aligned_bytes > BR_LIMIT - BR_EXTRA) return -EINVAL;
    uint32_t pc = (cols + 63u) & ~63u, pr = (rows + 63u) & ~63u;
    if (!max_batch || max_batch > 8u || fmt > 3u) return -EINVAL;
    uint32_t limit = (BR_VECTOR / sizeof(float)) / pc;
    if (limit > max_batch) limit = max_batch;
    uint32_t bits = fmt == 0 ? 8u : 5u - fmt;
    uint32_t tile_row = (pc / 64u) * (512u * bits + 128u);
    if ((uint64_t)offset + (uint64_t)(pr / 64u) * tile_row > aligned_bytes) return -EINVAL;
    for (uint32_t m = 0; m < tokens; ) {
        uint32_t mb = tokens - m < limit ? tokens - m : limit;
        uint32_t strip = ((BR_VECTOR / sizeof(float)) / mb) & ~63u;
        for (uint32_t r = 0; r < pr; r += strip) {
            uint32_t sr = pr - r < strip ? pr - r : strip;
            uint32_t meta[4] = { fmt, sr, pc, had };
            uint32_t count = rows - r < sr ? rows - r : sr;
            int rc = rpc_strip(h, weights, aligned_bytes, offset + (r / 64u) * tile_row,
                               meta, mb, cols, rows, count, x + (size_t)m * cols,
                               y + (size_t)m * rows + r);
            if (rc) return rc;
        }
        m += mb;
    }
    return 0;
}

static lean_obj_res cdsp_miss(void) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string("libcdsprpc.so unavailable")));
}

static int cdsp_bind(void) {
    if (__atomic_load_n(&g_cdsp, __ATOMIC_ACQUIRE)) return 0;
    pthread_mutex_lock(&g_cdsp_mu);
    int ok = 0;
    if (!__atomic_load_n(&g_cdsp, __ATOMIC_RELAXED)) {
#if defined(__GLIBC__) && defined(__linux__)
        const char *path = getenv("LINFER_CDSP_BIONIC");
        if (path && path[0] == '/') {
            bridge_path = strdup(path);
            if (!bridge_path) { pthread_mutex_unlock(&g_cdsp_mu); return -1; }
            g_open = bridge_open; g_close = bridge_close; g_invoke = bridge_invoke;
            g_rpcmem_alloc = bridge_alloc; g_rpcmem_free = bridge_free;
            __atomic_store_n(&g_cdsp, &bridge_sock, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&g_cdsp_mu);
            return 0;
        }
#endif
        void *so = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        if (!so) { ok = -1; }
        else {
            cdsp_session_fn f_sess = (cdsp_session_fn)dlsym(so, "remote_session_control");
            cdsp_open_fn f_open = (cdsp_open_fn)dlsym(so, "remote_handle64_open");
            cdsp_invoke_fn f_inv = (cdsp_invoke_fn)dlsym(so, "remote_handle64_invoke");
            cdsp_close_fn f_close = (cdsp_close_fn)dlsym(so, "remote_handle64_close");
            if (!f_sess || !f_open || !f_inv || !f_close) { dlclose(so); ok = -1; }
            else {
                g_session = f_sess; g_open = f_open; g_invoke = f_inv; g_close = f_close;
                rpcmem_init_fn f_rinit = (rpcmem_init_fn)dlsym(so, "rpcmem_init");
                if (f_rinit) f_rinit();
                g_rpcmem_alloc = (rpcmem_alloc_fn)dlsym(so, "rpcmem_alloc");
                g_rpcmem_free = (rpcmem_free_fn)dlsym(so, "rpcmem_free");
                __atomic_store_n(&g_cdsp, so, __ATOMIC_RELEASE);
            }
        }
    }
    pthread_mutex_unlock(&g_cdsp_mu);
    return ok;
}

static lean_obj_res cdsp_rc(int rc) {
    char msg[64]; snprintf(msg, sizeof msg, "linfer_cdsp: rc %d", rc);
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

LEAN_EXPORT lean_obj_res linfer_cdsp_open(b_lean_obj_arg uri_obj) {
    const char *uri = lean_string_cstr(uri_obj);
    size_t n = strlen(uri);
    if (n == 0) return linfer_err("empty CDSP URI", EINVAL);
    if (n + 1 != lean_string_size(uri_obj)) return linfer_err("CDSP URI contains a NUL byte", EINVAL);
    if (cdsp_bind() != 0) return cdsp_miss();
    struct { int d; int e; } req = {3, 1};
    int rc = bridge_path ? 0 : g_session(2, &req, 8);
    if (rc) return cdsp_rc(rc);
    uint64_t h64 = 0;
    if ((rc = g_open(uri, &h64))) return cdsp_rc(rc);
    return lean_io_result_mk_ok(lean_box_uint64(h64));
}

LEAN_EXPORT lean_obj_res linfer_cdsp_probe(uint64_t h64) {
    if (cdsp_bind() != 0) return cdsp_miss();
    uint32_t out[8] = {0}; cdsp_arg pra[1]; memset(pra, 0, sizeof pra);
    pra[0].buf.pv = out; pra[0].buf.nLen = sizeof out;
    int rc = g_invoke(h64, (0u << 24) | (0u << 16) | (1u << 8), pra);
    if (rc) return cdsp_rc(rc);
    lean_object *ba = lean_alloc_sarray(1, 32, 32);
    memcpy(lean_sarray_cptr(ba), out, 32);
    return lean_io_result_mk_ok(ba);
}

LEAN_EXPORT lean_obj_res linfer_cdsp_gemv(uint64_t h64, uint32_t fmt, uint32_t rows, uint32_t cols, uint32_t had_block, b_lean_obj_arg w_obj, b_lean_obj_arg x_obj) {
    if (!lean_is_sarray(w_obj) || !lean_is_sarray(x_obj))
        return linfer_err("gemv buffer is not a ByteArray", EINVAL);
    if (!rows || rows > 65536u || (rows & 63u)) return linfer_err("gemv rows rejected", EINVAL);
    uint64_t y_bytes = (uint64_t)rows * 4u;
    if (y_bytes > SIZE_MAX) return linfer_err("gemv y overflow", EOVERFLOW);
    if (cdsp_bind() != 0) return cdsp_miss();
    uint32_t meta[4] = {fmt, rows, cols, had_block}; uint64_t ticks = 0;
    lean_object *y = lean_alloc_sarray(1, (size_t)y_bytes, (size_t)y_bytes);
    memset(lean_sarray_cptr(y), 0, (size_t)y_bytes);
    cdsp_arg pra[5]; memset(pra, 0, sizeof pra);
    pra[0].buf.pv = meta; pra[0].buf.nLen = sizeof meta;
    pra[1].buf.pv = lean_sarray_cptr(w_obj); pra[1].buf.nLen = lean_sarray_size(w_obj);
    pra[2].buf.pv = lean_sarray_cptr(x_obj); pra[2].buf.nLen = lean_sarray_size(x_obj);
    pra[3].buf.pv = lean_sarray_cptr(y); pra[3].buf.nLen = (size_t)y_bytes;
    pra[4].buf.pv = &ticks; pra[4].buf.nLen = sizeof ticks;
    int rc = g_invoke(h64, (1u << 24) | (3u << 16) | (2u << 8), pra);
    if (rc) { lean_dec_ref(y); return cdsp_rc(rc); }
    return lean_io_result_mk_ok(y);
}

/* === O_DIRECT VA-Bank Table & Super-Tile GEMM === */
typedef struct ExpertCache ExpertCache;
typedef struct {
    int in_use, closing, paged, is_rpcmem, fd;
    uint32_t gen, active_ops;
    uint8_t *ptr;
    uint64_t file_off, byte_len, file_size;
    ExpertCache *cache;
} LinferBank;

static pthread_mutex_t g_bank_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_bank_cv = PTHREAD_COND_INITIALIZER;
static LinferBank g_banks[LINFER_MAX_BANKS];

static LinferBank *bank_acquire(uint64_t hid) {
    if ((hid >> 48) != 0u) return NULL;
    uint32_t slot = (uint32_t)(hid & 0xFFFFu), gen = (uint32_t)(hid >> 16);
    if (slot == 0u || slot > LINFER_MAX_BANKS) return NULL;
    pthread_mutex_lock(&g_bank_mu);
    LinferBank *b = &g_banks[slot - 1u];
    if (!b->in_use || b->closing || b->gen != gen) { pthread_mutex_unlock(&g_bank_mu); return NULL; }
    b->active_ops++;
    pthread_mutex_unlock(&g_bank_mu);
    return b;
}

static void bank_release(LinferBank *b) {
    pthread_mutex_lock(&g_bank_mu);
    if (--b->active_ops == 0u && b->closing) pthread_cond_broadcast(&g_bank_cv);
    pthread_mutex_unlock(&g_bank_mu);
}

/* Owner bank leases pin the mapping. g_bank_mu guards metadata only, never
   weight I/O or GEMMs. An exclusive busy slot pins both projections. */
typedef struct {
    const LinferBank *down;
    uint32_t gen, busy;
    uint64_t gu_off, dn_off, recent;
} ExpertSlot;

struct ExpertCache {
    uint64_t stats[7]; /* capacity, hits, admissions, evictions, bypasses, saved bytes, mapped bytes */
    uint64_t clock, gu_bytes, dn_bytes;
    size_t payload, stride, dn_start;
    ExpertSlot slots[];
};

static int cache_free_locked(LinferBank *b) {
    if (b->cache && munmap(b->cache, (size_t)b->cache->stats[6])) return errno;
    b->cache = NULL;
    return 0;
}

static int cache_set_locked(LinferBank *b, uint64_t budget, uint64_t gu, uint64_t dn, uint64_t *used) {
    *used = 0;
    if (b->active_ops != 1 || b->closing) return EBUSY;
    if (!budget) return cache_free_locked(b);
    if (b->cache) return EBUSY;
    if (!b->paged || !gu || !dn || gu > b->byte_len || budget > PTRDIFF_MAX) return EINVAL;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || page % LINFER_PAGE) return ENOTSUP;
    budget -= budget % (uint64_t)page;
    if (gu > budget || dn > budget - gu || budget <= sizeof(ExpertCache)) return 0;
    uint64_t align = LINFER_PAGE;
    uint64_t mid = (gu + align - 1) / align * align;
    uint64_t stride = mid + (dn + align - 1) / align * align;
    uint64_t n = (budget - sizeof(ExpertCache)) / (stride + sizeof(ExpertSlot));
    if (n > b->byte_len / gu) n = b->byte_len / gu;
    if (!n) return 0;
    /* budget and stride are 4 KiB multiples, so rounding metadata up to 4 KiB
       still fits. Account for the final partial OS page even on 16 KiB hosts. */
    uint64_t payload = (sizeof(ExpertCache) + n * sizeof(ExpertSlot) + align - 1) / align * align;
    uint64_t total = (payload + n * stride + page - 1) / page * page;
    if (total > budget) return EOVERFLOW;
    ExpertCache *a = mmap(NULL, (size_t)total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (a == MAP_FAILED) return errno;
    a->stats[0] = n;
    a->stats[6] = total;
    a->gu_bytes = gu; a->dn_bytes = dn;
    a->payload = (size_t)payload; a->stride = (size_t)stride; a->dn_start = (size_t)mid;
    b->cache = a;
    *used = total;
    return 0;
}

LEAN_EXPORT lean_obj_res linfer_bank_cache_set(uint64_t bank_id, uint64_t budget_bytes, uint64_t gu_bytes, uint64_t dn_bytes) {
    LinferBank *b = bank_acquire(bank_id);
    if (!b) return linfer_err("invalid cache bank", EINVAL);
    uint64_t used;
    pthread_mutex_lock(&g_bank_mu);
    int rc = cache_set_locked(b, budget_bytes, gu_bytes, dn_bytes, &used);
    pthread_mutex_unlock(&g_bank_mu);
    bank_release(b);
    if (rc) return linfer_err("bank cache configuration", rc);
    return lean_io_result_mk_ok(lean_box_uint64(used));
}

LEAN_EXPORT lean_obj_res linfer_bank_cache_get(uint64_t bank_id, uint32_t tag) {
    if (tag >= 7) return linfer_err("invalid cache counter", EINVAL);
    LinferBank *b = bank_acquire(bank_id);
    if (!b) return linfer_err("invalid cache bank", EINVAL);
    pthread_mutex_lock(&g_bank_mu);
    uint64_t value = b->cache ? b->cache->stats[tag] : 0;
    pthread_mutex_unlock(&g_bank_mu);
    bank_release(b);
    return lean_io_result_mk_ok(lean_box_uint64(value));
}

/* Called after draining this bank. Remove references in other owners before
   reusing its slot, even if a future generation counter wraps. */
static int cache_close_locked(LinferBank *b) {
    int rc = cache_free_locked(b);
    if (rc) return rc;
    for (unsigned j = 0; j < LINFER_MAX_BANKS; ++j) {
        ExpertCache *a = g_banks[j].cache;
        if (!a) continue;
        for (size_t i = 0; i < a->stats[0]; ++i)
            if (a->slots[i].down == b) a->slots[i].down = NULL;
    }
    return 0;
}


static int odirect_read_span(int fd, uint64_t file_off, uint64_t file_size, uint8_t *dst, uint64_t len) {
    if (file_size > (uint64_t)INT64_MAX - 4095ULL) return EOVERFLOW;
    if (file_off > file_size || len > file_size - file_off) return EIO;
    uint64_t base = file_off & ~4095ULL, end = (file_off + len + 4095ULL) & ~4095ULL;
    uint64_t span = end - base;
    void *bounce = NULL;
    size_t chunk_cap = (span < (4ULL << 20)) ? (size_t)span : (4u << 20);
    int rc = posix_memalign(&bounce, LINFER_PAGE, chunk_cap);
    if (rc != 0) return rc;
    uint64_t cur = base;
    while (cur < file_off + len) {
        size_t ask = (end - cur < chunk_cap) ? (size_t)(end - cur) : chunk_cap;
        size_t got = 0;
        while (got < ask && cur + got < file_size) {
            ssize_t n = pread(fd, (char *)bounce + got, ask - got, (off_t)(cur + got));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { int e = (n < 0) ? errno : EIO; free(bounce); return e; }
            got += (size_t)n;
        }
        uint64_t c0 = (cur < file_off) ? file_off : cur;
        uint64_t c1 = (cur + got > file_off + len) ? (file_off + len) : (cur + got);
        if (c1 <= c0) { free(bounce); return EIO; }
        memcpy(dst + (c0 - file_off), (uint8_t *)bounce + (c0 - cur), (size_t)(c1 - c0));
        cur += ask;
    }
    free(bounce);
    return 0;
}

LEAN_EXPORT lean_obj_res linfer_bank_open(b_lean_obj_arg path, uint64_t file_off, uint64_t byte_len, uint64_t cdsp_h64, uint32_t paged) {
    const char *s = lean_string_cstr(path);
    size_t n = strlen(s);
    if (n == 0 || n + 1 != lean_string_size(path)) return linfer_err("invalid bank path", EINVAL);
    if (file_off % LINFER_PAGE != 0 || byte_len == 0 || byte_len > (16ULL << 30))
        return linfer_err("invalid bank offset or byte_len", EINVAL);
    int fd = open_uncached(s, O_RDONLY);
    if (fd < 0) return linfer_err("uncached open failed", errno);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        int e = errno; close(fd); return linfer_err("bank fstat failed", e ? e : EINVAL);
    }
    uint64_t fsz = (uint64_t)st.st_size;
    if (file_off > fsz || byte_len > fsz - file_off) {
        close(fd); return linfer_err("bank range past EOF", EIO);
    }
    uint8_t *ptr = NULL; int is_rpc = 0;
    if (!paged) {
        uint64_t alen = (byte_len + 4095ULL) & ~4095ULL;
        if (cdsp_h64 != 0 && alen + BR_EXTRA <= BR_LIMIT && cdsp_bind() == 0 && g_rpcmem_alloc && g_rpcmem_free) {
            uint8_t *base = g_rpcmem_alloc(25, 1u, (int)alen + BR_EXTRA);
            if (!base && !bridge_path) base = g_rpcmem_alloc(25, 0u, (int)alen + BR_EXTRA);
            if (base) {
                memset(base, 0, BR_CTRL);
                ptr = base + BR_CTRL;
                is_rpc = 1;
            }
        }
        if (!ptr) {
            int rc = posix_memalign((void **)&ptr, LINFER_PAGE, (size_t)alen);
            if (rc != 0) { close(fd); return linfer_err("bank posix_memalign failed", rc); }
        }
        if (alen > byte_len) memset(ptr + byte_len, 0, (size_t)(alen - byte_len));
        int rrc = odirect_read_span(fd, file_off, fsz, ptr, byte_len);
        close(fd); fd = -1;
        if (rrc != 0) {
            if (is_rpc) g_rpcmem_free(ptr - BR_CTRL); else free(ptr);
            return linfer_err("bank O_DIRECT preload failed", rrc);
        }
    }
    pthread_mutex_lock(&g_bank_mu);
    for (uint32_t i = 0; i < LINFER_MAX_BANKS; i++) {
        if (!g_banks[i].in_use) {
            uint32_t g = g_banks[i].gen + 1u; if (g == 0u) g = 1u;
            g_banks[i] = (LinferBank){ 1, 0, paged ? 1 : 0, is_rpc, fd, g, 0u, ptr, file_off, byte_len, fsz, NULL };
            uint64_t hid = ((uint64_t)g << 16) | (i + 1u);
            pthread_mutex_unlock(&g_bank_mu);
            return lean_io_result_mk_ok(lean_box_uint64(hid));
        }
    }
    pthread_mutex_unlock(&g_bank_mu);
    if (fd >= 0) close(fd);
    if (ptr) { if (is_rpc) g_rpcmem_free(ptr - BR_CTRL); else free(ptr); }
    return linfer_err("bank table full", ENOMEM);
}

#ifdef LINFER_ENABLE_CUDA
#include "../cuda/dispatch.h"
#endif

LEAN_EXPORT lean_obj_res linfer_bank_close(uint64_t bank_id) {
    if ((bank_id >> 48) != 0u) return linfer_err("invalid bank_id", EINVAL);
    uint32_t slot = (uint32_t)(bank_id & 0xFFFFu), gen = (uint32_t)(bank_id >> 16);
    if (slot == 0u || slot > LINFER_MAX_BANKS) return linfer_err("invalid bank_id", EINVAL);
    pthread_mutex_lock(&g_bank_mu);
    LinferBank *b = &g_banks[slot - 1u];
    if (!b->in_use || b->closing || b->gen != gen) {
        pthread_mutex_unlock(&g_bank_mu); return linfer_err("stale or closed bank_id", EINVAL);
    }
    b->closing = 1;
    while (b->active_ops > 0u) pthread_cond_wait(&g_bank_cv, &g_bank_mu);
    int rc = cache_close_locked(b);
    if (rc) {
        b->closing = 0;
        pthread_mutex_unlock(&g_bank_mu);
        return linfer_err("bank cache cleanup", rc);
    }
#ifdef LINFER_ENABLE_CUDA
    rc = cuda_drop_bank(bank_id, b);
    if (rc) {
        b->closing = 0;
        pthread_mutex_unlock(&g_bank_mu);
        return linfer_err("CUDA bank cleanup", rc);
    }
#endif
    uint8_t *ptr = b->ptr; int is_rpc = b->is_rpcmem, fd = b->fd;
    b->ptr = NULL; b->fd = -1; b->in_use = 0; b->closing = 0; b->gen++;
    pthread_mutex_unlock(&g_bank_mu);
    if (fd >= 0) close(fd);
    if (ptr) { if (is_rpc && g_rpcmem_free) g_rpcmem_free(ptr - BR_CTRL); else free(ptr); }
    return lean_io_result_mk_ok(lean_box(0));
}

static inline float host_bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } c = { (uint32_t)b << 16 }; return c.f;
}
static inline float host_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, em = h & 0x7FFFu;
    union { uint32_t u; float f; } c;
    if (em >= 0x0400u && em < 0x7C00u) c.u = sign | ((em + 0x1C000u) << 13);
    else if (em == 0u) c.u = sign;
    else if (em >= 0x7C00u) c.u = sign | 0x7F800000u | ((em & 0x3FFu) << 13);
    else { uint32_t e = 113u, m = em; while ((m & 0x400u) == 0) { m <<= 1; e--; } c.u = sign | (e << 23) | ((m & 0x3FFu) << 13); }
    return c.f;
}
static void host_fwht64(float *x) {
    for (uint32_t len = 1; len < 64u; len <<= 1)
        for (uint32_t i = 0; i < 64u; i += (len << 1))
            for (uint32_t j = 0; j < len; j++) {
                float a = x[i + j], b = x[i + j + len]; x[i + j] = a + b; x[i + j + len] = a - b;
            }
    for (uint32_t i = 0; i < 64u; i++) x[i] *= 0.125f;
}

LEAN_EXPORT lean_obj_res linfer_bank_read_f32(uint64_t bank_id, uint64_t in_bank_off, uint32_t count, uint32_t dtype_tag) {
    if (count == 0u || count > (64u << 20)) return linfer_err("invalid read count", EINVAL);
    uint64_t eb = (dtype_tag == 0u) ? 1u : (dtype_tag == 5u) ? 2u : (dtype_tag == 6u) ? 4u : 0u;
    if (eb == 0u) return linfer_err("unsupported dtype_tag", EINVAL);
    uint64_t raw_len = (uint64_t)count * eb, out_len = (dtype_tag == 0u) ? raw_len : ((uint64_t)count * 4u);
    LinferBank *b = bank_acquire(bank_id);
    if (!b) return linfer_err("invalid bank_id", EINVAL);
    if (in_bank_off > b->byte_len || raw_len > b->byte_len - in_bank_off) {
        bank_release(b); return linfer_err("bank read out of bounds", EINVAL);
    }
    uint8_t *tmp = NULL; const uint8_t *src = NULL;
    if (b->paged) {
        tmp = (uint8_t *)malloc((size_t)raw_len);
        if (!tmp) { bank_release(b); return linfer_err("malloc failed", ENOMEM); }
        int rrc = odirect_read_span(b->fd, b->file_off + in_bank_off, b->file_size, tmp, raw_len);
        if (rrc != 0) { free(tmp); bank_release(b); return linfer_err("paged pread failed", rrc); }
        src = tmp;
    } else src = b->ptr + in_bank_off;
    lean_object *ba = lean_alloc_sarray(1, (size_t)out_len, (size_t)out_len);
    if (dtype_tag == 0u || dtype_tag == 6u) {
        memcpy(lean_sarray_cptr(ba), src, (size_t)out_len);
    } else {
        float *dst = (float *)lean_sarray_cptr(ba);
        for (uint32_t i = 0; i < count; i++) {
            uint16_t u = (uint16_t)src[2u * i] | ((uint16_t)src[2u * i + 1u] << 8);
            dst[i] = host_bf16_to_f32(u);
        }
    }
    if (tmp) free(tmp);
    bank_release(b);
    return lean_io_result_mk_ok(ba);
}

static uint64_t g_byte_expand[256];
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static int g_use_avx2 = 0;
#endif
static pthread_once_t g_gemm_once = PTHREAD_ONCE_INIT;

static void gemm_init_once(void) {
    for (uint32_t b = 0; b < 256u; b++) {
        uint64_t v = 0;
        for (uint32_t j = 0; j < 8u; j++) v |= (uint64_t)((b >> j) & 1u) << (8u * j);
        g_byte_expand[b] = v;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2")) g_use_avx2 = 1;
#elif defined(LINFER_ARM_DOT)
#if defined(__linux__) && defined(HWCAP_ASIMDDP)
#if defined(LINFER_ARM_I8MM)
    g_use_i8mm = (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#endif
    g_use_dot = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
    g_use_dot = 1; /* compiler target requires dotprod */
#endif
#endif
}

static inline void unpack_group64(const uint8_t *gp, uint32_t cdsp_fmt, uint32_t bits, uint8_t *u64) {
    if (cdsp_fmt == 1u) {
        for (uint32_t i = 0; i < 32u; i++) {
            uint8_t v = gp[i];
            u64[2u * i] = v & 0x0Fu;
            u64[2u * i + 1u] = v >> 4;
        }
    } else {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        for (uint32_t by = 0; by < 8u; by++) {
            uint64_t acc8 = 0;
            for (uint32_t p = 0; p < bits; p++) acc8 |= g_byte_expand[gp[8u * p + by]] << p;
            memcpy(u64 + 8u * by, &acc8, 8u);
        }
#else
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t by = k >> 3, bi = k & 7u, u = 0u;
            for (uint32_t p = 0; p < bits; p++) u |= (((uint32_t)gp[8u * p + by] >> bi) & 1u) << p;
            u64[k] = (uint8_t)u;
        }
#endif
    }
}

LEAN_EXPORT lean_obj_res linfer_bank_embed_row(uint64_t bank_id, uint64_t in_bank_off, uint32_t fmt_tag, uint32_t rows, uint32_t cols, uint32_t had_block, uint32_t row_idx) {
    if (!rows || rows > (1u << 24) || !cols || cols > 65536u || row_idx >= rows)
        return linfer_err("invalid embed_row args", EINVAL);
    if (fmt_tag == 5u || fmt_tag == 6u) {
        uint64_t eb = (fmt_tag == 5u) ? 2u : 4u, delta = (uint64_t)row_idx * cols * eb;
        if (delta > UINT64_MAX - in_bank_off) return linfer_err("embed_row offset overflow", EOVERFLOW);
        return linfer_bank_read_f32(bank_id, in_bank_off + delta, cols, fmt_tag);
    }
    if (fmt_tag > 3u) return linfer_err("unsupported embed fmt_tag", EINVAL);
    pthread_once(&g_gemm_once, gemm_init_once);
    uint32_t cdsp_fmt = 3u - fmt_tag;
    uint32_t bits = (cdsp_fmt == 0u) ? 8u : (cdsp_fmt == 1u) ? 4u : (cdsp_fmt == 2u) ? 3u : 2u;
    float offset = (cdsp_fmt == 0u) ? -128.f : (cdsp_fmt == 1u) ? -8.f : (cdsp_fmt == 2u) ? -4.f : -1.5f;
    uint32_t gb = 8u * bits, pb = 64u * gb, total_st = pb + 128u;
    uint32_t pad_rows = (rows + 63u) & ~63u, pad_cols = (cols + 63u) & ~63u;
    uint32_t col_tiles = pad_cols >> 6, rt = row_idx >> 6, lr = row_idx & 63u;
    uint64_t need_w = (uint64_t)(pad_rows >> 6) * col_tiles * total_st;
    uint64_t rt_off = in_bank_off + (uint64_t)rt * col_tiles * total_st, rt_len = (uint64_t)col_tiles * total_st;
    LinferBank *b = bank_acquire(bank_id);
    if (!b) return linfer_err("invalid bank_id", EINVAL);
    if (in_bank_off > b->byte_len || need_w > b->byte_len - in_bank_off) {
        bank_release(b); return linfer_err("embed_row out of bounds", EINVAL);
    }
    uint8_t *tmp = NULL; const uint8_t *rt_ptr = NULL;
    if (b->paged) {
        tmp = (uint8_t *)malloc((size_t)rt_len);
        if (!tmp) { bank_release(b); return linfer_err("malloc failed", ENOMEM); }
        int rrc = odirect_read_span(b->fd, b->file_off + rt_off, b->file_size, tmp, rt_len);
        if (rrc != 0) { free(tmp); bank_release(b); return linfer_err("paged embed pread failed", rrc); }
        rt_ptr = tmp;
    } else rt_ptr = b->ptr + rt_off;
    float *row_pad = (float *)calloc(pad_cols, sizeof(float));
    if (!row_pad) { if (tmp) free(tmp); bank_release(b); return linfer_err("calloc failed", ENOMEM); }
    uint8_t u64[64];
    for (uint32_t cg = 0; cg < col_tiles; cg++) {
        const uint8_t *st = rt_ptr + (size_t)cg * total_st, *gp = st + lr * gb;
        uint16_t sb = (uint16_t)st[pb + lr * 2u] | ((uint16_t)st[pb + lr * 2u + 1u] << 8);
        float sc = host_fp16_to_f32(sb), *dst = row_pad + (cg << 6);
        unpack_group64(gp, cdsp_fmt, bits, u64);
        for (uint32_t k = 0; k < 64u; k++) dst[k] = sc * ((float)u64[k] + offset);
        if (had_block == 64u && fmt_tag <= 2u) host_fwht64(dst);
    }
    if (tmp) free(tmp);
    bank_release(b);
    lean_object *ba = lean_alloc_sarray(1, (size_t)cols * 4u, (size_t)cols * 4u);
    memcpy(lean_sarray_cptr(ba), row_pad, (size_t)cols * 4u);
    free(row_pad);
    return lean_io_result_mk_ok(ba);
}

typedef struct {
    uint32_t fmt_tag, cdsp_fmt, bits, gb, pb, total_st, m_tok, rows, cols, col_tiles;
    const uint8_t *w_ptr;
    const float *x_raw, *xs_all, *bias_all;
    const int8_t *xq_all;
    float *y_out;
} HostGemmCtx;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static inline int32_t hsum256_epi32_avx2(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2")))
static void host_gemm_quant_range_avx2(const HostGemmCtx *c, uint32_t r0, uint32_t r1) {
    uint32_t ct = c->col_tiles, tst = c->total_st, gb = c->gb, pb = c->pb, bits = c->bits;
    const __m256i ones = _mm256_set1_epi16(1), m7 = _mm256_set1_epi8(0x7F), m6 = _mm256_set1_epi8(0x40);
    uint8_t u64[64] __attribute__((aligned(32)));
    for (uint32_t r = r0; r < r1; r++) {
        uint32_t rt = r >> 6, lr = r & 63u;
        float acc[16];
        for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16u) {
            uint32_t mb = (c->m_tok - m0 < 16u) ? (c->m_tok - m0) : 16u;
            for (uint32_t m = 0; m < mb; m++) acc[m] = 0.f;
            for (uint32_t cg = 0; cg < ct; cg++) {
                const uint8_t *st = c->w_ptr + (size_t)(rt * ct + cg) * tst, *gp = st + lr * gb;
                uint16_t sb = (uint16_t)st[pb + lr * 2u] | ((uint16_t)st[pb + lr * 2u + 1u] << 8);
                float sc = host_fp16_to_f32(sb);
                unpack_group64(gp, c->cdsp_fmt, bits, u64);
                __m256i u0 = _mm256_load_si256((const __m256i *)u64);
                __m256i u1 = _mm256_load_si256((const __m256i *)(u64 + 32));
                if (bits <= 4u) {
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *xq = c->xq_all + idx * 64u;
                        __m256i x0 = _mm256_loadu_si256((const __m256i *)xq);
                        __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + 32));
                        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x0), ones);
                        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x1), ones);
                        int32_t dot = hsum256_epi32_avx2(_mm256_add_epi32(p0, p1));
                        acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                    }
                } else {
                    __m256i lo0 = _mm256_and_si256(u0, m7), lo1 = _mm256_and_si256(u1, m7);
                    __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(u0, 1), m6);
                    __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(u1, 1), m6);
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *xq = c->xq_all + idx * 64u;
                        __m256i x0 = _mm256_loadu_si256((const __m256i *)xq);
                        __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + 32));
                        __m256i sl = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(lo0, x0), ones),
                                                      _mm256_madd_epi16(_mm256_maddubs_epi16(lo1, x1), ones));
                        __m256i sh = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(hi0, x0), ones),
                                                      _mm256_madd_epi16(_mm256_maddubs_epi16(hi1, x1), ones));
                        int32_t dot = hsum256_epi32_avx2(_mm256_add_epi32(sl, _mm256_slli_epi32(sh, 1)));
                        acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                    }
                }
            }
            for (uint32_t m = 0; m < mb; m++) c->y_out[(size_t)(m0 + m) * c->rows + r] = acc[m];
        }
    }
}
#endif

#if defined(__aarch64__)
static inline int32_t dot64_u7_i8_neon(const uint8_t *u, const int8_t *x) {
    int8x16_t u0 = vreinterpretq_s8_u8(vld1q_u8(u)), u1 = vreinterpretq_s8_u8(vld1q_u8(u + 16));
    int8x16_t u2 = vreinterpretq_s8_u8(vld1q_u8(u + 32)), u3 = vreinterpretq_s8_u8(vld1q_u8(u + 48));
    int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
    int16x8_t p01 = vmlal_s8(vmull_s8(vget_low_s8(u0), vget_low_s8(x0)), vget_high_s8(u0), vget_high_s8(x0));
    int16x8_t p23 = vmlal_s8(vmull_s8(vget_low_s8(u1), vget_low_s8(x1)), vget_high_s8(u1), vget_high_s8(x1));
    int16x8_t p45 = vmlal_s8(vmull_s8(vget_low_s8(u2), vget_low_s8(x2)), vget_high_s8(u2), vget_high_s8(x2));
    int16x8_t p67 = vmlal_s8(vmull_s8(vget_low_s8(u3), vget_low_s8(x3)), vget_high_s8(u3), vget_high_s8(x3));
    int32x4_t acc = vpaddlq_s16(p01);
    acc = vpadalq_s16(acc, p23);
    acc = vpadalq_s16(acc, p45);
    acc = vpadalq_s16(acc, p67);
    return vaddvq_s32(acc);
}
#endif

#if defined(LINFER_ARM_DOT)
static const uint8_t g_hq_bit[16] = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
static const uint8_t g_hq_idx_lo[4][16] = {
    {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1},
    {2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3},
    {4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5},
    {6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7}
};
static const uint8_t g_hq_idx_hi[4][16] = {
    {8,8,8,8,8,8,8,8,9,9,9,9,9,9,9,9},
    {10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11},
    {12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13},
    {14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15}
};

static inline void hq234_unpack(const uint8_t *gp, uint32_t bits, int8x16_t w[4]) {
    if (bits == 4u) {
        uint8x16_t m0f = vdupq_n_u8(15);
        uint8x16_t v0 = vld1q_u8(gp), v1 = vld1q_u8(gp + 16);
        w[0] = vreinterpretq_s8_u8(vzip1q_u8(vandq_u8(v0, m0f), vshrq_n_u8(v0, 4)));
        w[1] = vreinterpretq_s8_u8(vzip2q_u8(vandq_u8(v0, m0f), vshrq_n_u8(v0, 4)));
        w[2] = vreinterpretq_s8_u8(vzip1q_u8(vandq_u8(v1, m0f), vshrq_n_u8(v1, 4)));
        w[3] = vreinterpretq_s8_u8(vzip2q_u8(vandq_u8(v1, m0f), vshrq_n_u8(v1, 4)));
        return;
    }
    uint8x16_t bit = vld1q_u8(g_hq_bit), p01 = vld1q_u8(gp);
    if (bits == 2u) {
        for (int i = 0; i < 4; ++i) {
            uint8x16_t t0 = vtstq_u8(vqtbl1q_u8(p01, vld1q_u8(g_hq_idx_lo[i])), bit);
            uint8x16_t t1 = vtstq_u8(vqtbl1q_u8(p01, vld1q_u8(g_hq_idx_hi[i])), bit);
            w[i] = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(t0, 7), vaddq_u8(t1, t1)));
        }
    } else {
        uint8x16_t p2 = vcombine_u8(vld1_u8(gp + 16), vdup_n_u8(0));
        for (int i = 0; i < 4; ++i) {
            uint8x16_t ilo = vld1q_u8(g_hq_idx_lo[i]);
            uint8x16_t t0 = vtstq_u8(vqtbl1q_u8(p01, ilo), bit);
            uint8x16_t t1 = vtstq_u8(vqtbl1q_u8(p01, vld1q_u8(g_hq_idx_hi[i])), bit);
            uint8x16_t t2 = vtstq_u8(vqtbl1q_u8(p2, ilo), bit);
            uint8x16_t u = vsubq_u8(vshrq_n_u8(t0, 7), vaddq_u8(t1, t1));
            w[i] = vreinterpretq_s8_u8(vsubq_u8(u, vshlq_n_u8(t2, 2)));
        }
    }
}

static inline uint8x16x4_t hq8_unpack(const uint8_t *gp) {
    uint8x16x4_t levels;
    uint8x16_t v0 = vld1q_u8(gp), v1 = vld1q_u8(gp + 16);
    uint8x16_t v2 = vld1q_u8(gp + 32), v3 = vld1q_u8(gp + 48);
    uint8x16_t z02 = vzip1q_u8(v0, v1), z13 = vzip2q_u8(v0, v1);
    uint8x16_t z46 = vzip1q_u8(v2, v3), z57 = vzip2q_u8(v2, v3);
    uint32x4_t q0_lo = vreinterpretq_u32_u8(vzip1q_u8(z02, z13));
    uint32x4_t q0_hi = vreinterpretq_u32_u8(vzip2q_u8(z02, z13));
    uint32x4_t q4_lo = vreinterpretq_u32_u8(vzip1q_u8(z46, z57));
    uint32x4_t q4_hi = vreinterpretq_u32_u8(vzip2q_u8(z46, z57));
    uint64x2_t raw[4] = {
        vreinterpretq_u64_u32(vzip1q_u32(q0_lo, q4_lo)),
        vreinterpretq_u64_u32(vzip2q_u32(q0_lo, q4_lo)),
        vreinterpretq_u64_u32(vzip1q_u32(q0_hi, q4_hi)),
        vreinterpretq_u64_u32(vzip2q_u32(q0_hi, q4_hi))
    };
    uint64x2_t m_aa = vdupq_n_u64(0x00aa00aa00aa00aaULL);
    uint64x2_t m_cc = vdupq_n_u64(0x0000cccc0000ccccULL);
    uint64x2_t m_f0 = vdupq_n_u64(0x00000000f0f0f0f0ULL);
    for (int i = 0; i < 4; ++i) {
        uint64x2_t u = raw[i];
        uint64x2_t t = vandq_u64(veorq_u64(u, vshrq_n_u64(u, 7)), m_aa);
        u = veorq_u64(u, veorq_u64(t, vshlq_n_u64(t, 7)));
        t = vandq_u64(veorq_u64(u, vshrq_n_u64(u, 14)), m_cc);
        u = veorq_u64(u, veorq_u64(t, vshlq_n_u64(t, 14)));
        t = vandq_u64(veorq_u64(u, vshrq_n_u64(u, 28)), m_f0);
        u = veorq_u64(u, veorq_u64(t, vshlq_n_u64(t, 28)));
        levels.val[i] = vreinterpretq_u8_u64(u);
    }
    return levels;
}

#if defined(LINFER_ARM_I8MM)
#if defined(__clang__)
__attribute__((target("i8mm")))
#else
__attribute__((target("+i8mm")))
#endif
static void host_gemm_usdot8(const HostGemmCtx *c, uint32_t r0, uint32_t r1) {
    uint32_t ct = c->col_tiles, r = r0;
    while (r < r1) {
        if ((r & 3u) == 0u && r + 4u <= r1 && c->m_tok == 1u) {
            uint32_t lr = r & 63u;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (uint32_t cg = 0; cg < ct; ++cg) {
                const uint8_t *st = c->w_ptr + ((size_t)(r >> 6) * ct + cg) * c->total_st;
                const uint8_t *gp = st + lr * 64u, *sp = st + c->pb + 2 * lr;
                const int8_t *x = c->xq_all + (size_t)cg * 64u;
                int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16);
                int8x16_t x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                int32x4_t d[4];
                for (int k = 0; k < 4; ++k) {
                    uint8x16x4_t lv = hq8_unpack(gp + k * 64u);
                    int32x4_t acc = vusdotq_s32(vdupq_n_s32(0), lv.val[0], x0);
                    acc = vusdotq_s32(acc, lv.val[1], x1);
                    acc = vusdotq_s32(acc, lv.val[2], x2);
                    d[k] = vusdotq_s32(acc, lv.val[3], x3);
                }
                float xs = c->xs_all[cg], bs = c->bias_all[cg];
                a0 += host_fp16_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8)) * ((float)vaddvq_s32(d[0]) * xs + bs);
                a1 += host_fp16_to_f32((uint16_t)sp[2] | ((uint16_t)sp[3] << 8)) * ((float)vaddvq_s32(d[1]) * xs + bs);
                a2 += host_fp16_to_f32((uint16_t)sp[4] | ((uint16_t)sp[5] << 8)) * ((float)vaddvq_s32(d[2]) * xs + bs);
                a3 += host_fp16_to_f32((uint16_t)sp[6] | ((uint16_t)sp[7] << 8)) * ((float)vaddvq_s32(d[3]) * xs + bs);
            }
            c->y_out[r] = a0; c->y_out[r + 1] = a1; c->y_out[r + 2] = a2; c->y_out[r + 3] = a3;
            r += 4u;
            continue;
        }
        if ((r & 3u) == 0u && r + 4u <= r1) {
            uint32_t lr = r & 63u;
            for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16) {
                uint32_t mb = c->m_tok - m0 < 16 ? c->m_tok - m0 : 16;
                float a0[16] = {0}, a1[16] = {0}, a2[16] = {0}, a3[16] = {0};
                for (uint32_t cg = 0; cg < ct; ++cg) {
                    const uint8_t *st = c->w_ptr + ((size_t)(r >> 6) * ct + cg) * c->total_st;
                    const uint8_t *gp = st + lr * 64u, *sp = st + c->pb + 2 * lr;
                    float sc0 = host_fp16_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
                    float sc1 = host_fp16_to_f32((uint16_t)sp[2] | ((uint16_t)sp[3] << 8));
                    float sc2 = host_fp16_to_f32((uint16_t)sp[4] | ((uint16_t)sp[5] << 8));
                    float sc3 = host_fp16_to_f32((uint16_t)sp[6] | ((uint16_t)sp[7] << 8));
                    uint8x16x4_t l0 = hq8_unpack(gp), l1 = hq8_unpack(gp + 64u);
                    uint8x16x4_t l2 = hq8_unpack(gp + 128u), l3 = hq8_unpack(gp + 192u);
                    for (uint32_t m = 0; m < mb; ++m) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *x = c->xq_all + idx * 64;
                        int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                        int32x4_t d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                        for (int i = 0; i < 4; ++i) {
                            int8x16_t xv = vld1q_s8(x + 16 * i);
                            d0 = vusdotq_s32(d0, l0.val[i], xv);
                            d1 = vusdotq_s32(d1, l1.val[i], xv);
                            d2 = vusdotq_s32(d2, l2.val[i], xv);
                            d3 = vusdotq_s32(d3, l3.val[i], xv);
                        }
                        float xs = c->xs_all[idx], bs = c->bias_all[idx];
                        a0[m] += sc0 * ((float)vaddvq_s32(d0) * xs + bs);
                        a1[m] += sc1 * ((float)vaddvq_s32(d1) * xs + bs);
                        a2[m] += sc2 * ((float)vaddvq_s32(d2) * xs + bs);
                        a3[m] += sc3 * ((float)vaddvq_s32(d3) * xs + bs);
                    }
                }
                for (uint32_t m = 0; m < mb; ++m) {
                    float *ym = c->y_out + (size_t)(m0 + m) * c->rows;
                    ym[r] = a0[m]; ym[r + 1] = a1[m]; ym[r + 2] = a2[m]; ym[r + 3] = a3[m];
                }
            }
            r += 4u;
            continue;
        }
        uint32_t lr = r & 63u;
        for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16) {
            uint32_t mb = c->m_tok - m0 < 16 ? c->m_tok - m0 : 16;
            float acc[16] = {0};
            for (uint32_t cg = 0; cg < ct; ++cg) {
                const uint8_t *st = c->w_ptr + ((size_t)(r >> 6) * ct + cg) * c->total_st;
                const uint8_t *gp = st + lr * c->gb, *scale = st + c->pb + 2 * lr;
                float sc = host_fp16_to_f32((uint16_t)scale[0] | ((uint16_t)scale[1] << 8));
                uint8x16x4_t levels = hq8_unpack(gp);
                for (uint32_t m = 0; m < mb; ++m) {
                    size_t idx = (size_t)(m0 + m) * ct + cg;
                    const int8_t *x = c->xq_all + idx * 64;
                    int32x4_t d = vdupq_n_s32(0);
                    for (int i = 0; i < 4; ++i)
                        d = vusdotq_s32(d, levels.val[i], vld1q_s8(x + 16*i));
                    acc[m] += sc * ((float)vaddvq_s32(d) * c->xs_all[idx] + c->bias_all[idx]);
                }
            }
            for (uint32_t m = 0; m < mb; ++m) c->y_out[(size_t)(m0 + m) * c->rows + r] = acc[m];
        }
        ++r;
    }
}
#endif

#if !defined(__ARM_FEATURE_DOTPROD)
#if defined(__clang__)
__attribute__((target("dotprod")))
#else
__attribute__((target("+dotprod")))
#endif
#endif
static void host_gemm_dot8(const HostGemmCtx *c, uint32_t r0, uint32_t r1) {
    uint32_t ct = c->col_tiles;
    uint8x16_t m127 = vdupq_n_u8(127), m64 = vdupq_n_u8(64);
    for (uint32_t r = r0; r < r1; ++r) {
        uint32_t lr = r & 63u;
        for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16) {
            uint32_t mb = c->m_tok - m0 < 16 ? c->m_tok - m0 : 16;
            float acc[16] = {0};
            for (uint32_t cg = 0; cg < ct; ++cg) {
                const uint8_t *st = c->w_ptr + ((size_t)(r >> 6) * ct + cg) * c->total_st;
                const uint8_t *gp = st + lr * c->gb, *scale = st + c->pb + 2 * lr;
                float sc = host_fp16_to_f32((uint16_t)scale[0] | ((uint16_t)scale[1] << 8));
                /* Both halves fit signed bytes. Restore bit 7 after SDOT. */
                int8x16_t lo[4], hi[4];
                uint8x16x4_t levels = hq8_unpack(gp);
                for (int i = 0; i < 4; ++i) {
                    uint8x16_t v = levels.val[i];
                    lo[i] = vreinterpretq_s8_u8(vandq_u8(v, m127));
                    hi[i] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 1), m64));
                }
                for (uint32_t m = 0; m < mb; ++m) {
                    size_t idx = (size_t)(m0 + m) * ct + cg;
                    const int8_t *x = c->xq_all + idx * 64;
                    int32x4_t l = vdupq_n_s32(0), h = vdupq_n_s32(0);
                    for (int i = 0; i < 4; ++i) {
                        int8x16_t v = vld1q_s8(x + 16*i);
                        l = vdotq_s32(l, lo[i], v);
                        h = vdotq_s32(h, hi[i], v);
                    }
                    int32x4_t d = vaddq_s32(l, vshlq_n_s32(h, 1));
                    acc[m] += sc * ((float)vaddvq_s32(d) * c->xs_all[idx] + c->bias_all[idx]);
                }
            }
            for (uint32_t m = 0; m < mb; ++m) c->y_out[(size_t)(m0 + m) * c->rows + r] = acc[m];
        }
    }
}

#if !defined(__ARM_FEATURE_DOTPROD)
#if defined(__clang__)
__attribute__((target("dotprod")))
#else
__attribute__((target("+dotprod")))
#endif
#endif
static void host_gemm_dot(const HostGemmCtx *c, uint32_t r0, uint32_t r1) {
    uint32_t ct = c->col_tiles, bits = c->bits, gb = c->gb, r = r0;
    while (r < r1) {
        if ((r & 3u) == 0u && r + 4u <= r1 && c->m_tok == 1u) {
            uint32_t lr = r & 63u;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (uint32_t cg = 0; cg < ct; ++cg) {
                const uint8_t *st = c->w_ptr + ((size_t)(r >> 6) * ct + cg) * c->total_st;
                const uint8_t *gp = st + lr * gb, *sp = st + c->pb + 2 * lr;
                const int8_t *x = c->xq_all + (size_t)cg * 64u;
                int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16);
                int8x16_t x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                int32x4_t d[4];
                for (int k = 0; k < 4; ++k) {
                    int8x16_t w[4];
                    hq234_unpack(gp + k * gb, bits, w);
                    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w[0], x0);
                    acc = vdotq_s32(acc, w[1], x1);
                    acc = vdotq_s32(acc, w[2], x2);
                    d[k] = vdotq_s32(acc, w[3], x3);
                }
                float xs = c->xs_all[cg], bs = c->bias_all[cg];
                a0 += host_fp16_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8)) * ((float)vaddvq_s32(d[0]) * xs + bs);
                a1 += host_fp16_to_f32((uint16_t)sp[2] | ((uint16_t)sp[3] << 8)) * ((float)vaddvq_s32(d[1]) * xs + bs);
                a2 += host_fp16_to_f32((uint16_t)sp[4] | ((uint16_t)sp[5] << 8)) * ((float)vaddvq_s32(d[2]) * xs + bs);
                a3 += host_fp16_to_f32((uint16_t)sp[6] | ((uint16_t)sp[7] << 8)) * ((float)vaddvq_s32(d[3]) * xs + bs);
            }
            c->y_out[r] = a0; c->y_out[r + 1] = a1; c->y_out[r + 2] = a2; c->y_out[r + 3] = a3;
            r += 4u;
            continue;
        }
        if ((r & 3u) == 0u && r + 4u <= r1) {
            uint32_t lr = r & 63u;
            for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16) {
                uint32_t mb = c->m_tok - m0 < 16 ? c->m_tok - m0 : 16;
                float a0[16] = {0}, a1[16] = {0}, a2[16] = {0}, a3[16] = {0};
                for (uint32_t cg = 0; cg < ct; ++cg) {
                    const uint8_t *st = c->w_ptr + ((size_t)(r >> 6) * ct + cg) * c->total_st;
                    const uint8_t *gp = st + lr * gb, *sp = st + c->pb + 2 * lr;
                    float sc0 = host_fp16_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
                    float sc1 = host_fp16_to_f32((uint16_t)sp[2] | ((uint16_t)sp[3] << 8));
                    float sc2 = host_fp16_to_f32((uint16_t)sp[4] | ((uint16_t)sp[5] << 8));
                    float sc3 = host_fp16_to_f32((uint16_t)sp[6] | ((uint16_t)sp[7] << 8));
                    int8x16_t w0[4], w1[4], w2[4], w3[4];
                    hq234_unpack(gp, bits, w0);
                    hq234_unpack(gp + gb, bits, w1);
                    hq234_unpack(gp + 2 * gb, bits, w2);
                    hq234_unpack(gp + 3 * gb, bits, w3);
                    for (uint32_t m = 0; m < mb; ++m) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *x = c->xq_all + idx * 64;
                        int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                        int32x4_t d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                        for (int i = 0; i < 4; ++i) {
                            int8x16_t xv = vld1q_s8(x + 16 * i);
                            d0 = vdotq_s32(d0, w0[i], xv);
                            d1 = vdotq_s32(d1, w1[i], xv);
                            d2 = vdotq_s32(d2, w2[i], xv);
                            d3 = vdotq_s32(d3, w3[i], xv);
                        }
                        float xs = c->xs_all[idx], bs = c->bias_all[idx];
                        a0[m] += sc0 * ((float)vaddvq_s32(d0) * xs + bs);
                        a1[m] += sc1 * ((float)vaddvq_s32(d1) * xs + bs);
                        a2[m] += sc2 * ((float)vaddvq_s32(d2) * xs + bs);
                        a3[m] += sc3 * ((float)vaddvq_s32(d3) * xs + bs);
                    }
                }
                for (uint32_t m = 0; m < mb; ++m) {
                    float *ym = c->y_out + (size_t)(m0 + m) * c->rows;
                    ym[r] = a0[m]; ym[r + 1] = a1[m]; ym[r + 2] = a2[m]; ym[r + 3] = a3[m];
                }
            }
            r += 4u;
            continue;
        }
        uint32_t lr = r & 63u;
        for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16) {
            uint32_t mb = c->m_tok - m0 < 16 ? c->m_tok - m0 : 16;
            float acc[16] = {0};
            for (uint32_t cg = 0; cg < ct; ++cg) {
                const uint8_t *st = c->w_ptr + ((size_t)(r >> 6) * ct + cg) * c->total_st;
                const uint8_t *gp = st + lr * gb, *scale = st + c->pb + 2 * lr;
                float sc = host_fp16_to_f32((uint16_t)scale[0] | ((uint16_t)scale[1] << 8));
                int8x16_t w[4];
                hq234_unpack(gp, bits, w);
                for (uint32_t m = 0; m < mb; ++m) {
                    size_t idx = (size_t)(m0 + m) * ct + cg;
                    const int8_t *x = c->xq_all + idx * 64;
                    int32x4_t d = vdupq_n_s32(0);
                    for (int i = 0; i < 4; ++i) d = vdotq_s32(d, w[i], vld1q_s8(x + 16*i));
                    acc[m] += sc * ((float)vaddvq_s32(d) * c->xs_all[idx] + c->bias_all[idx]);
                }
            }
            for (uint32_t m = 0; m < mb; ++m) c->y_out[(size_t)(m0 + m) * c->rows + r] = acc[m];
        }
        ++r;
    }
}
#endif

static void host_gemm_range(const HostGemmCtx *c, uint32_t r0, uint32_t r1) {
    if (r0 >= r1) return;
    if (c->fmt_tag == 5u || c->fmt_tag == 6u) {
        for (uint32_t r = r0; r < r1; r++) {
            for (uint32_t m = 0; m < c->m_tok; m++) {
                const float *xm = c->x_raw + (size_t)m * c->cols;
                float acc = 0.f;
                if (c->fmt_tag == 5u) {
                    const uint8_t *wb = c->w_ptr + (size_t)r * c->cols * 2u;
                    for (uint32_t k = 0; k < c->cols; k++) {
                        uint16_t u = (uint16_t)wb[2u * k] | ((uint16_t)wb[2u * k + 1u] << 8);
                        acc += host_bf16_to_f32(u) * xm[k];
                    }
                } else {
                    const uint8_t *wb = c->w_ptr + (size_t)r * c->cols * 4u;
                    for (uint32_t k = 0; k < c->cols; k++) {
                        float wf; memcpy(&wf, wb + 4u * k, 4u);
                        acc += wf * xm[k];
                    }
                }
                c->y_out[(size_t)m * c->rows + r] = acc;
            }
        }
        return;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (g_use_avx2) { host_gemm_quant_range_avx2(c, r0, r1); return; }
#elif defined(LINFER_ARM_DOT)
#if defined(LINFER_ARM_I8MM)
    if (g_use_i8mm && c->bits == 8) { host_gemm_usdot8(c, r0, r1); return; }
#endif
    if (g_use_dot && c->bits == 8) { host_gemm_dot8(c, r0, r1); return; }
    if (g_use_dot && c->bits >= 2 && c->bits <= 4) { host_gemm_dot(c, r0, r1); return; }
#endif
    uint32_t ct = c->col_tiles, tst = c->total_st, gb = c->gb, pb = c->pb, bits = c->bits;
    uint8_t u64[64] __attribute__((aligned(16)));
    for (uint32_t r = r0; r < r1; r++) {
        uint32_t rt = r >> 6, lr = r & 63u;
        float acc[16];
        for (uint32_t m0 = 0; m0 < c->m_tok; m0 += 16u) {
            uint32_t mb = (c->m_tok - m0 < 16u) ? (c->m_tok - m0) : 16u;
            for (uint32_t m = 0; m < mb; m++) acc[m] = 0.f;
            for (uint32_t cg = 0; cg < ct; cg++) {
                const uint8_t *st = c->w_ptr + (size_t)(rt * ct + cg) * tst, *gp = st + lr * gb;
                uint16_t sb = (uint16_t)st[pb + lr * 2u] | ((uint16_t)st[pb + lr * 2u + 1u] << 8);
                float sc = host_fp16_to_f32(sb);
                unpack_group64(gp, c->cdsp_fmt, bits, u64);
#if defined(__aarch64__)
                if (bits <= 4u) {
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        int32_t dot = dot64_u7_i8_neon(u64, c->xq_all + idx * 64u);
                        acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                    }
                } else {
                    uint8_t lo[64], hi[64];
                    uint8x16_t m7 = vdupq_n_u8(0x7Fu), m6 = vdupq_n_u8(0x40u);
                    for (uint32_t o = 0; o < 64u; o += 16u) {
                        uint8x16_t uv = vld1q_u8(u64 + o);
                        vst1q_u8(lo + o, vandq_u8(uv, m7));
                        vst1q_u8(hi + o, vandq_u8(vshrq_n_u8(uv, 1), m6));
                    }
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *xq = c->xq_all + idx * 64u;
                        int32_t dot = dot64_u7_i8_neon(lo, xq) + 2 * dot64_u7_i8_neon(hi, xq);
                        acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                    }
                }
#else
                for (uint32_t m = 0; m < mb; m++) {
                    size_t idx = (size_t)(m0 + m) * ct + cg;
                    const int8_t *xq = c->xq_all + idx * 64u;
                    int32_t dot = 0;
                    for (uint32_t k = 0; k < 64u; k++) dot += (int32_t)u64[k] * (int32_t)xq[k];
                    acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                }
#endif
            }
            for (uint32_t m = 0; m < mb; m++) c->y_out[(size_t)(m0 + m) * c->rows + r] = acc[m];
        }
    }
}

static void host_gemm_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const HostGemmCtx *c = (const HostGemmCtx *)vctx;
    uint32_t per = (c->rows + nth - 1u) / nth;
    uint32_t r0 = tid * per, r1 = (r0 + per < c->rows) ? (r0 + per) : c->rows;
    host_gemm_range(c, r0, r1);
}

typedef struct {
    HostGemmCtx base;
    uint32_t by_tokens, step, next_pos;
} GemmStealCtx;

static void host_gemm_steal_par(const void *vctx, uint32_t tid, uint32_t nth) {
    (void)tid; (void)nth;
    GemmStealCtx *s = (GemmStealCtx *)vctx;
    const HostGemmCtx *c = &s->base;
    if (s->by_tokens) {
        for (;;) {
            uint32_t m0 = __atomic_fetch_add(&s->next_pos, s->step, __ATOMIC_RELAXED);
            if (m0 >= c->m_tok) break;
            uint32_t mb = (m0 + s->step < c->m_tok) ? s->step : (c->m_tok - m0);
            HostGemmCtx sub = *c;
            sub.m_tok = mb;
            if (c->x_raw) sub.x_raw = c->x_raw + (size_t)m0 * c->cols;
            if (c->xq_all) sub.xq_all = c->xq_all + (size_t)m0 * c->col_tiles * 64u;
            if (c->xs_all) sub.xs_all = c->xs_all + (size_t)m0 * c->col_tiles;
            if (c->bias_all) sub.bias_all = c->bias_all + (size_t)m0 * c->col_tiles;
            sub.y_out = c->y_out + (size_t)m0 * c->rows;
            host_gemm_range(&sub, 0u, c->rows);
        }
    } else {
        for (;;) {
            uint32_t r0 = __atomic_fetch_add(&s->next_pos, s->step, __ATOMIC_RELAXED);
            if (r0 >= c->rows) break;
            uint32_t r1 = (r0 + s->step < c->rows) ? (r0 + s->step) : c->rows;
            host_gemm_range(c, r0, r1);
        }
    }
}

static void quant_act_tiles(const float *x_in, uint32_t m_tok, uint32_t cols, uint32_t do_fwht, float offset, int8_t *xq_all, float *xs_all, float *bias_all, float *x_work) {
    uint32_t pad_cols = (cols + 63u) & ~63u, ct = pad_cols >> 6;
    for (uint32_t m = 0; m < m_tok; m++) {
        if (pad_cols > cols) memset(x_work + cols, 0, (size_t)(pad_cols - cols) * 4u);
        memcpy(x_work, x_in + (size_t)m * cols, (size_t)cols * 4u);
        if (do_fwht) for (uint32_t cg = 0; cg < ct; cg++) host_fwht64(x_work + (cg << 6));
        for (uint32_t cg = 0; cg < ct; cg++) {
            const float *xg = x_work + (cg << 6);
            float amax = 0.f;
            for (uint32_t i = 0; i < 64u; i++) {
                float v = xg[i]; if (!(v == v)) v = 0.f;
                float a = v < 0.f ? -v : v; if (a > amax) amax = a;
            }
            if (!(amax <= 3.4e38f)) amax = 3.4e38f;
            float xs = amax / 127.f, inv = (xs > 0.f) ? (1.f / xs) : 0.f;
            if (xs == 0.f) xs = 1.f;
            int32_t sx = 0;
            int8_t *xq = xq_all + ((size_t)m * ct + cg) * 64u;
            for (uint32_t i = 0; i < 64u; i++) {
                float v = xg[i]; if (!(v == v)) v = 0.f;
                float q = v * inv;
                if (q > 127.f) q = 127.f; else if (q < -128.f) q = -128.f;
                int8_t qi = (int8_t)(q >= 0.f ? (int)(q + 0.5f) : (int)(q - 0.5f));
                xq[i] = qi; sx += qi;
            }
            size_t idx = (size_t)m * ct + cg;
            xs_all[idx] = xs; bias_all[idx] = offset * (float)sx * xs;
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_bank_gemm(uint64_t cdsp_h64, uint64_t src_bank_id, uint64_t in_bank_off, uint32_t fmt_tag, uint32_t m_tokens, uint32_t rows, uint32_t cols, uint32_t had_block, b_lean_obj_arg x_obj) {
    if (!lean_is_sarray(x_obj)) return linfer_err("x_f32 is not a ByteArray", EINVAL);
    if (!m_tokens || m_tokens > 4096u || !rows || rows > 300000u || !cols || cols > 65536u)
        return linfer_err("gemm shape rejected", EINVAL);
    if (fmt_tag > 6u || fmt_tag == 4u) return linfer_err("unsupported gemm fmt_tag", EINVAL);
    pthread_once(&g_gemm_once, gemm_init_once);
    uint64_t x_need = (uint64_t)m_tokens * cols * 4u, y_need = (uint64_t)m_tokens * rows * 4u;
    if (lean_sarray_size(x_obj) != x_need) return linfer_err("x_f32 byte length mismatch", EINVAL);
    uint32_t cdsp_fmt = (fmt_tag <= 3u) ? (3u - fmt_tag) : 0u;
    uint32_t bits = (cdsp_fmt == 0u) ? 8u : (cdsp_fmt == 1u) ? 4u : (cdsp_fmt == 2u) ? 3u : 2u;
    float offset = (cdsp_fmt == 0u) ? -128.f : (cdsp_fmt == 1u) ? -8.f : (cdsp_fmt == 2u) ? -4.f : -1.5f;
    uint32_t gb = 8u * bits, pb = 64u * gb, tst = pb + 128u;
    uint32_t pad_rows = (rows + 63u) & ~63u, pad_cols = (cols + 63u) & ~63u, ct = pad_cols >> 6;
    uint64_t need_w = (fmt_tag <= 3u) ? ((uint64_t)(pad_rows >> 6) * ct * tst)
                                      : ((uint64_t)rows * cols * ((fmt_tag == 5u) ? 2u : 4u));
    LinferBank *b = bank_acquire(src_bank_id);
    if (!b) return linfer_err("invalid src_bank_id", EINVAL);
    if (in_bank_off > b->byte_len || need_w > b->byte_len - in_bank_off) {
        bank_release(b); return linfer_err("gemm weight slice out of bounds", EINVAL);
    }
    uint8_t *tmp_w = NULL; const uint8_t *w_ptr = NULL;
#ifdef LINFER_ENABLE_CUDA
    const char *cuda_mib = !cdsp_h64 && fmt_tag <= 3u ? getenv("LINFER_CUDA_MIB") : NULL;
    if (!cuda_mib)
#endif
    {
        if (b->paged) {
            tmp_w = (uint8_t *)malloc((size_t)need_w);
            if (!tmp_w) { bank_release(b); return linfer_err("malloc weight failed", ENOMEM); }
            int rrc = odirect_read_span(b->fd, b->file_off + in_bank_off, b->file_size, tmp_w, need_w);
            if (rrc != 0) { free(tmp_w); bank_release(b); return linfer_err("paged weight pread failed", rrc); }
            w_ptr = tmp_w;
        } else w_ptr = b->ptr + in_bank_off;
    }

    lean_object *y_ba = lean_alloc_sarray(1, (size_t)y_need, (size_t)y_need);
    float *y_out = (float *)lean_sarray_cptr(y_ba);
    const float *x_in = (const float *)lean_sarray_cptr(x_obj);

    if (cdsp_h64 != 0 && b->is_rpcmem && fmt_tag <= 3u &&
        (uint64_t)rows * cols >= 4194304ULL && cdsp_bind() == 0) {
        const char *opt = getenv("LINFER_CDSP_BATCH");
        int batched = opt && !strcmp(opt, "1");
        if (batched || m_tokens <= 2u) {
            int rc = rpc_projection(cdsp_h64, b->ptr, (uint32_t)((b->byte_len + 4095u) & ~4095ULL),
                                    (uint32_t)in_bank_off, cdsp_fmt,
                                    had_block == 64u && fmt_tag <= 2u ? 64u : 0u,
                                    m_tokens, rows, cols, batched ? 8u : 1u, x_in, y_out);
            free(tmp_w); bank_release(b);
            if (rc) { lean_dec_ref(y_ba); return cdsp_rc(rc); }
            return lean_io_result_mk_ok(y_ba);
        }
    }

    int8_t *xq_all = NULL; float *xs_all = NULL, *bias_all = NULL, *x_work = NULL;
    if (fmt_tag <= 3u) {
        size_t tot_tiles = (size_t)m_tokens * ct;
        xq_all = (int8_t *)malloc(tot_tiles * 64u);
        xs_all = (float *)malloc(tot_tiles * sizeof(float));
        bias_all = (float *)malloc(tot_tiles * sizeof(float));
        x_work = (float *)calloc(pad_cols, sizeof(float));
        if (!xq_all || !xs_all || !bias_all || !x_work) {
            free(xq_all); free(xs_all); free(bias_all); free(x_work);
            free(tmp_w); bank_release(b); lean_dec_ref(y_ba);
            return linfer_err("host gemm quant alloc failed", ENOMEM);
        }
        quant_act_tiles(x_in, m_tokens, cols, (had_block == 64u && fmt_tag <= 2u) ? 1u : 0u,
                        offset, xq_all, xs_all, bias_all, x_work);
        free(x_work);
    }

#ifdef LINFER_ENABLE_CUDA
    if (cuda_mib) {
        int rc = cuda_projection(cuda_mib, b, src_bank_id, in_bank_off, need_w, xq_all,
                                 xs_all, bias_all, y_out, bits, rows, ct, m_tokens);
        free(xq_all); free(xs_all); free(bias_all);
        bank_release(b);
        if (rc) { lean_dec_ref(y_ba); return linfer_err("CUDA projection", rc); }
        return lean_io_result_mk_ok(y_ba);
    }
#endif
    HostGemmCtx ctx = { fmt_tag, cdsp_fmt, bits, gb, pb, tst, m_tokens, rows, cols, ct,
                        w_ptr, x_in, xs_all, bias_all, xq_all, y_out };
    if ((uint64_t)rows * cols * m_tokens < 262144ULL) {
        host_gemm_range(&ctx, 0u, rows);
    } else if (rows < 64u && m_tokens >= 4u) {
        GemmStealCtx sctx = { ctx, 1u, 4u, 0u };
        par_run((m_tokens + 3u) / 4u, host_gemm_steal_par, &sctx);
    } else {
        uint32_t step = (rows >= 8192u) ? 64u : (rows >= 512u) ? 16u : 4u;
        GemmStealCtx sctx = { ctx, 0u, step, 0u };
        par_run((rows + step - 1u) / step, host_gemm_steal_par, &sctx);
    }
    free(xq_all); free(xs_all); free(bias_all); free(tmp_w);
    bank_release(b);
    return lean_io_result_mk_ok(y_ba);
}

/* === Parallel Gated DeltaNet, Block-4 QSA Online Softmax, and Logits Argmax/NLL === */
typedef struct {
    uint32_t m_tok, nk, nv, hd, emit_all;
    float eps;
    const float *conv_out, *qn_all, *kn_all, *a_in, *b_in, *z_in, *alog, *dtb, *norm_w;
    float *core_out, *rec_out;
} DeltaNetCtx;

static inline float fast_softplus(float x) {
    return (x > 20.f) ? x : ((x < -20.f) ? expf(x) : log1pf(expf(x)));
}

static void deltanet_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const DeltaNetCtx *c = (const DeltaNetCtx *)vctx;
    uint32_t per = (c->nv + nth - 1u) / nth;
    uint32_t h0 = tid * per, h1 = (h0 + per < c->nv) ? (h0 + per) : c->nv;
    uint32_t hd = c->hd, hdd = hd * hd, key_dim = c->nk * hd, val_dim = c->nv * hd;
    uint32_t conv_dim = 2u * key_dim + val_dim, v_ratio = (c->nv / c->nk > 0u) ? (c->nv / c->nk) : 1u;
    size_t st = (size_t)c->nv * hdd;
    float *rec_work = c->emit_all ? (c->rec_out + (size_t)(c->m_tok - 1u) * st) : c->rec_out;
    float kv_mem[512], tok_v[512];
    for (uint32_t hv = h0; hv < h1; hv++) {
        uint32_t hk = hv / v_ratio; if (hk >= c->nk) hk = c->nk - 1u;
        float *rec = rec_work + (size_t)hv * hdd;
        float neg_exp_a = -expf(c->alog[hv]), dt_b = c->dtb[hv];
        for (uint32_t m = 0; m < c->m_tok; m++) {
            const float *qv = c->qn_all + ((size_t)m * c->nk + hk) * hd;
            const float *kv = c->kn_all + ((size_t)m * c->nk + hk) * hd;
            const float *vv = c->conv_out + (size_t)m * conv_dim + 2u * key_dim + (size_t)hv * hd;
            float beta = 1.f / (1.f + expf(-c->b_in[(size_t)m * c->nv + hv]));
            float decay = expf(neg_exp_a * fast_softplus(c->a_in[(size_t)m * c->nv + hv] + dt_b));
            for (uint32_t j = 0; j < hd; j++) {
                const float *rj = rec + (size_t)j * hd;
                float s = 0.f;
                for (uint32_t i = 0; i < hd; i++) s += (decay * rj[i]) * kv[i];
                kv_mem[j] = s;
            }
            float ss = 0.f;
            for (uint32_t j = 0; j < hd; j++) {
                float *rj = rec + (size_t)j * hd;
                float dj = (vv[j] - kv_mem[j]) * beta, oj = 0.f;
                for (uint32_t i = 0; i < hd; i++) {
                    float sn = decay * rj[i] + kv[i] * dj;
                    rj[i] = sn; oj += sn * qv[i];
                }
                tok_v[j] = oj; ss += oj * oj;
            }
            if (c->emit_all && m + 1u < c->m_tok)
                memcpy(c->rec_out + (size_t)m * st + (size_t)hv * hdd, rec, (size_t)hdd * sizeof(float));
            float inv = 1.f / sqrtf(ss / (float)hd + c->eps);
            const float *zv = c->z_in + (size_t)m * val_dim + (size_t)hv * hd;
            float *od = c->core_out + (size_t)m * val_dim + (size_t)hv * hd;
            for (uint32_t j = 0; j < hd; j++)
                od[j] = (tok_v[j] * inv * c->norm_w[j]) * (1.f / (1.f + expf(-zv[j])));
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_deltanet_step(uint32_t m_tok, uint32_t nk, uint32_t nv, uint32_t hd_raw, double eps, b_lean_obj_arg conv_obj, b_lean_obj_arg a_obj, b_lean_obj_arg b_obj, b_lean_obj_arg z_obj, b_lean_obj_arg alog_obj, b_lean_obj_arg dtb_obj, b_lean_obj_arg norm_obj, b_lean_obj_arg rec_obj) {
    if (!lean_is_sarray(conv_obj) || !lean_is_sarray(a_obj) || !lean_is_sarray(b_obj) || !lean_is_sarray(z_obj) ||
        !lean_is_sarray(alog_obj) || !lean_is_sarray(dtb_obj) || !lean_is_sarray(norm_obj) || !lean_is_sarray(rec_obj))
        return linfer_err("deltanet arg is not ByteArray", EINVAL);
    if ((hd_raw >> 17) != 0u) return linfer_err("deltanet flags rejected", EINVAL);
    uint32_t emit_all = (hd_raw >> 16) & 1u, hd = hd_raw & 0xFFFFu;
    if (!m_tok || m_tok > (emit_all ? 8u : 4096u) || !nk || nk > 128u || nv < nk || nv > 256u || !hd || hd > 512u || !(eps > 0.0))
        return linfer_err("deltanet shape rejected", EINVAL);
    uint64_t kd = (uint64_t)nk * hd, vd = (uint64_t)nv * hd, cd = 2ULL * kd + vd, st = (uint64_t)nv * hd * hd;
    if (lean_sarray_size(conv_obj) != m_tok * cd * 4ULL || lean_sarray_size(a_obj) != (uint64_t)m_tok * nv * 4ULL ||
        lean_sarray_size(b_obj) != (uint64_t)m_tok * nv * 4ULL || lean_sarray_size(z_obj) != m_tok * vd * 4ULL ||
        lean_sarray_size(alog_obj) != (uint64_t)nv * 4ULL || lean_sarray_size(dtb_obj) != (uint64_t)nv * 4ULL ||
        lean_sarray_size(norm_obj) != (uint64_t)hd * 4ULL || lean_sarray_size(rec_obj) != st * 4ULL)
        return linfer_err("deltanet byte size mismatch", EINVAL);
    float *qkn = (float *)malloc((size_t)(2ULL * m_tok * kd) * sizeof(float));
    if (!qkn) return linfer_err("deltanet qkn alloc failed", ENOMEM);
    float *qn_all = qkn, *kn_all = qkn + (size_t)(m_tok * kd);
    const float *conv_in = (const float *)lean_sarray_cptr(conv_obj);
    float inv_sq = 1.f / sqrtf((float)hd), feps = (float)eps;
    for (uint32_t m = 0; m < m_tok; m++) {
        const float *cm = conv_in + (size_t)m * cd;
        for (uint32_t hk = 0; hk < nk; hk++) {
            const float *qs = cm + (size_t)hk * hd, *ks = cm + kd + (size_t)hk * hd;
            float sq = 0.f, sk = 0.f;
            for (uint32_t i = 0; i < hd; i++) { sq += qs[i] * qs[i]; sk += ks[i] * ks[i]; }
            float iq = inv_sq / sqrtf(sq + feps), ik = 1.f / sqrtf(sk + feps);
            float *qd = qn_all + ((size_t)m * nk + hk) * hd, *kd_p = kn_all + ((size_t)m * nk + hk) * hd;
            for (uint32_t i = 0; i < hd; i++) { qd[i] = qs[i] * iq; kd_p[i] = ks[i] * ik; }
        }
    }
    uint64_t n_snaps = emit_all ? m_tok : 1ULL;
    size_t out_bytes = (size_t)((m_tok * vd + n_snaps * st) * 4ULL);
    lean_object *out_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    float *core_out = (float *)lean_sarray_cptr(out_ba), *rec_out = core_out + (size_t)(m_tok * vd);
    memcpy(rec_out + (size_t)((n_snaps - 1ULL) * st), lean_sarray_cptr(rec_obj), (size_t)(st * 4ULL));
    DeltaNetCtx ctx = { m_tok, nk, nv, hd, emit_all, feps, conv_in, qn_all, kn_all,
                        (const float *)lean_sarray_cptr(a_obj), (const float *)lean_sarray_cptr(b_obj),
                        (const float *)lean_sarray_cptr(z_obj), (const float *)lean_sarray_cptr(alog_obj),
                        (const float *)lean_sarray_cptr(dtb_obj), (const float *)lean_sarray_cptr(norm_obj),
                        core_out, rec_out };
    par_run(nv, deltanet_par, &ctx);
    free(qkn);
    return lean_io_result_mk_ok(out_ba);
}

typedef struct {
    uint32_t m_tok, nq, nkv, hd, rdim, tot_kv;
    float eps, scale;
    const float *qg, *qn, *cs, *kc, *vc;
    const uint8_t *mask;
    float *out;
} QsaCtx;

static void qsa_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const QsaCtx *c = (const QsaCtx *)vctx;
    uint32_t jobs = c->m_tok * c->nq, per = (jobs + nth - 1u) / nth;
    uint32_t j0 = tid * per, j1 = (j0 + per < jobs) ? (j0 + per) : jobs;
    uint32_t hd = c->hd, half = c->rdim >> 1, q_tot = c->nq * hd, kv_tot = c->nkv * hd;
    uint32_t kv_grp = (c->nq / c->nkv > 0u) ? (c->nq / c->nkv) : 1u;
    float q_rot[1024], acc[1024];
    for (uint32_t jb = j0; jb < j1; jb++) {
        uint32_t m = jb / c->nq, hq = jb % c->nq;
        uint32_t hkv = hq / kv_grp; if (hkv >= c->nkv) hkv = c->nkv - 1u;
        const float *q_raw = c->qg + ((size_t)m * c->nq + hq) * (2u * hd), *g_raw = q_raw + hd;
        float ss = 0.f;
        for (uint32_t i = 0; i < hd; i++) ss += q_raw[i] * q_raw[i];
        float inv = 1.f / sqrtf(ss / (float)hd + c->eps);
        for (uint32_t i = 0; i < hd; i++) q_rot[i] = q_raw[i] * inv * (1.f + c->qn[i]);
        const float *cm = c->cs + (size_t)m * c->rdim, *sm = cm + half;
        for (uint32_t k = 0; k < half; k++) {
            float x1 = q_rot[k], x2 = q_rot[k + half];
            q_rot[k] = x1 * cm[k] - x2 * sm[k];
            q_rot[k + half] = x2 * cm[k] + x1 * sm[k];
        }
        float m_run = 0.f, l_run = 0.f;
        int has_any = 0;
        for (uint32_t i = 0; i < hd; i++) acc[i] = 0.f;
        const uint8_t *mm = c->mask + (size_t)m * c->tot_kv;
        for (uint32_t p = 0; p < c->tot_kv; p++) {
            if (!mm[p]) continue;
            const float *kp = c->kc + (size_t)p * kv_tot + (size_t)hkv * hd;
            const float *vp = c->vc + (size_t)p * kv_tot + (size_t)hkv * hd;
            float dot = 0.f;
            for (uint32_t i = 0; i < hd; i++) dot += q_rot[i] * kp[i];
            float sc = dot * c->scale;
            if (!has_any) {
                m_run = sc; l_run = 1.f; has_any = 1;
                for (uint32_t i = 0; i < hd; i++) acc[i] = vp[i];
            } else {
                float mn = (sc > m_run) ? sc : m_run;
                float alpha = expf(m_run - mn), pw = expf(sc - mn);
                m_run = mn; l_run = l_run * alpha + pw;
                for (uint32_t i = 0; i < hd; i++) acc[i] = acc[i] * alpha + pw * vp[i];
            }
        }
        float inv_l = (l_run > 0.f) ? (1.f / l_run) : 0.f;
        float *od = c->out + (size_t)m * q_tot + (size_t)hq * hd;
        for (uint32_t i = 0; i < hd; i++)
            od[i] = acc[i] * inv_l * (1.f / (1.f + expf(-g_raw[i])));
    }
}

LEAN_EXPORT lean_obj_res linfer_qsa_attend(uint32_t m_tok, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rdim, uint32_t tot_kv, double eps, b_lean_obj_arg qg_obj, b_lean_obj_arg qn_obj, b_lean_obj_arg cs_obj, b_lean_obj_arg kc_obj, b_lean_obj_arg vc_obj, b_lean_obj_arg mask_obj) {
    if (!lean_is_sarray(qg_obj) || !lean_is_sarray(qn_obj) || !lean_is_sarray(cs_obj) ||
        !lean_is_sarray(kc_obj) || !lean_is_sarray(vc_obj) || !lean_is_sarray(mask_obj))
        return linfer_err("qsa arg is not ByteArray", EINVAL);
    if (!m_tok || m_tok > 4096u || !nq || nq > 128u || !nkv || nkv > nq || hd < 2u || hd > 1024u ||
        rdim > hd || (rdim & 1u) || !tot_kv || tot_kv > 262144u || !(eps > 0.0))
        return linfer_err("qsa shape rejected", EINVAL);
    uint64_t qt = (uint64_t)nq * hd, kvt = (uint64_t)nkv * hd;
    if (lean_sarray_size(qg_obj) != m_tok * 2ULL * qt * 4ULL || lean_sarray_size(qn_obj) != (uint64_t)hd * 4ULL ||
        lean_sarray_size(cs_obj) != (uint64_t)m_tok * rdim * 4ULL || lean_sarray_size(kc_obj) != tot_kv * kvt * 4ULL ||
        lean_sarray_size(vc_obj) != tot_kv * kvt * 4ULL || lean_sarray_size(mask_obj) != (uint64_t)m_tok * tot_kv)
        return linfer_err("qsa byte size mismatch", EINVAL);
    size_t out_bytes = (size_t)(m_tok * qt * 4ULL);
    lean_object *out_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    QsaCtx ctx = { m_tok, nq, nkv, hd, rdim, tot_kv, (float)eps, 1.f / sqrtf((float)hd),
                   (const float *)lean_sarray_cptr(qg_obj), (const float *)lean_sarray_cptr(qn_obj),
                   (const float *)lean_sarray_cptr(cs_obj), (const float *)lean_sarray_cptr(kc_obj),
                   (const float *)lean_sarray_cptr(vc_obj), lean_sarray_cptr(mask_obj),
                   (float *)lean_sarray_cptr(out_ba) };
    par_run(m_tok * nq, qsa_par, &ctx);
    return lean_io_result_mk_ok(out_ba);
}

typedef struct {
    uint32_t m_tok, vocab, mode;
    const float *logits;
    const uint32_t *targets;
    uint32_t *argmax_out;
    double *nll_out;
} LogitsEvalCtx;

static void logits_eval_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const LogitsEvalCtx *c = (const LogitsEvalCtx *)vctx;
    uint32_t per = (c->m_tok + nth - 1u) / nth;
    uint32_t m0 = tid * per, m1 = (m0 + per < c->m_tok) ? (m0 + per) : c->m_tok;
    for (uint32_t m = m0; m < m1; m++) {
        const float *row = c->logits + (size_t)m * c->vocab;
        /* Disjoint workers publish row-local failure sentinels. Neither is a
           valid result and the caller checks every row before returning. */
        uint32_t best = 0u;
        float peak = row[0];
        for (uint32_t v = 0u; v < c->vocab; v++) {
            if (!isfinite(row[v])) { best = UINT32_MAX; break; }
            if (row[v] > peak) { best = v; peak = row[v]; }
        }
        if (c->mode == 0u) {
            c->argmax_out[m] = best;
        } else if (best == UINT32_MAX || c->targets[m] >= c->vocab) {
            c->nll_out[m] = -1.0;
        } else {
            double mx = (double)peak;
            double lse = 0.0;
            for (uint32_t v = 0u; v < c->vocab; v++) lse += exp((double)row[v] - mx);
            c->nll_out[m] = (mx - (double)row[c->targets[m]]) + log(lse);
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_logits_eval(uint32_t m_tok, uint32_t vocab, uint32_t mode, b_lean_obj_arg logits_obj, b_lean_obj_arg tgt_obj) {
    if (!lean_is_sarray(logits_obj) || !lean_is_sarray(tgt_obj))
        return linfer_err("logits_eval arg is not ByteArray", EINVAL);
    if (!m_tok || m_tok > 4096u || vocab < 2u || vocab > 1000000u || mode > 2u)
        return linfer_err("logits_eval shape rejected", EINVAL);
    if (lean_sarray_size(logits_obj) != (uint64_t)m_tok * vocab * 4ULL)
        return linfer_err("logits_eval byte size mismatch", EINVAL);
    if (mode != 0u && lean_sarray_size(tgt_obj) != (uint64_t)m_tok * 4ULL)
        return linfer_err("logits_eval targets byte size mismatch", EINVAL);
    if (mode == 0u) {
        lean_object *ba = lean_alloc_sarray(1, (size_t)m_tok * 4u, (size_t)m_tok * 4u);
        LogitsEvalCtx ctx = { m_tok, vocab, 0u, (const float *)lean_sarray_cptr(logits_obj),
                              NULL, (uint32_t *)lean_sarray_cptr(ba), NULL };
        par_run(m_tok, logits_eval_par, &ctx);
        for (uint32_t m = 0; m < m_tok; m++) {
            if (ctx.argmax_out[m] >= vocab) {
                lean_dec_ref(ba);
                return linfer_err("logits_eval nonfinite logit", EDOM);
            }
        }
        return lean_io_result_mk_ok(ba);
    } else {
        double *nlls = (double *)calloc(m_tok, sizeof(double));
        if (!nlls) return linfer_err("logits_eval alloc failed", ENOMEM);
        LogitsEvalCtx ctx = { m_tok, vocab, 1u, (const float *)lean_sarray_cptr(logits_obj),
                              (const uint32_t *)lean_sarray_cptr(tgt_obj), NULL, nlls };
        par_run(m_tok, logits_eval_par, &ctx);
        double total = 0.0;
        for (uint32_t m = 0; m < m_tok; m++) {
            if (!isfinite(nlls[m]) || nlls[m] < 0.0) {
                free(nlls);
                return linfer_err("logits_eval invalid target or nonfinite score", EDOM);
            }
            total += nlls[m];
        }
        /* Diagnostic mode adds the validated rows used in this same reduction. */
        size_t bytes = 8u + (mode == 2u ? (size_t)m_tok * 8u : 0u);
        lean_object *ba = lean_alloc_sarray(1, bytes, bytes);
        memcpy(lean_sarray_cptr(ba), &total, 8u);
        if (mode == 2u) memcpy(lean_sarray_cptr(ba) + 8u, nlls, bytes - 8u);
        free(nlls);
        return lean_io_result_mk_ok(ba);
    }
}

static uint32_t g_telem_phase, g_telem_tps10, g_telem_tokens;

LEAN_EXPORT lean_obj_res linfer_telemetry_set(uint32_t phase, uint32_t tps10, uint32_t tokens) {
    __atomic_store_n(&g_telem_tps10, tps10, __ATOMIC_RELAXED);
    __atomic_store_n(&g_telem_tokens, tokens, __ATOMIC_RELAXED);
    __atomic_store_n(&g_telem_phase, phase, __ATOMIC_RELEASE);
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_telemetry_get(uint32_t tag) {
    (void)tag;
    uint32_t snap[3];
    snap[0] = __atomic_load_n(&g_telem_phase, __ATOMIC_ACQUIRE);
    snap[1] = __atomic_load_n(&g_telem_tps10, __ATOMIC_RELAXED);
    snap[2] = __atomic_load_n(&g_telem_tokens, __ATOMIC_RELAXED);
    lean_object *ba = lean_alloc_sarray(1, 12u, 12u);
    memcpy(lean_sarray_cptr(ba), snap, 12u);
    return lean_io_result_mk_ok(ba);
}

/* === Unboxed Hyper-Connections, Causal Conv1d, and Parallel Routed MoE === */
typedef struct {
    uint32_t op, m_tok, hc, dim;
    float eps;
    const float *a, *b, *c;
    float *out;
} HyperOpCtx;

static void hyper_op_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const HyperOpCtx *x = (const HyperOpCtx *)vctx;
    uint32_t hc = x->hc, dim = x->dim, hcw = hc * dim;
    float hcf = (float)hc, inv_hc = 1.f / hcf;
    if (x->op == 0u) {
        uint32_t tot = x->m_tok * hc, per = (tot + nth - 1u) / nth;
        uint32_t g0 = tid * per, g1 = (g0 + per < tot) ? (g0 + per) : tot;
        for (uint32_t g = g0; g < g1; g++) {
            uint32_t s = g % hc;
            const float *src = x->a + (size_t)g * dim, *w = x->b + (size_t)s * dim;
            float *dst = x->out + (size_t)g * dim, ss = 0.f;
            for (uint32_t i = 0; i < dim; i++) ss += src[i] * src[i];
            float inv = 1.f / sqrtf(ss / (float)dim + x->eps);
            for (uint32_t i = 0; i < dim; i++) dst[i] = src[i] * inv * (1.f + w[i]);
        }
    } else if (x->op == 1u) {
        uint32_t per = (x->m_tok + nth - 1u) / nth;
        uint32_t m0 = tid * per, m1 = (m0 + per < x->m_tok) ? (m0 + per) : x->m_tok;
        for (uint32_t m = m0; m < m1; m++) {
            const float *nr = x->a + (size_t)m * hcw, *up = x->b + (size_t)m * hcw;
            float *dst = x->out + (size_t)m * dim;
            for (uint32_t i = 0; i < dim; i++) dst[i] = 0.f;
            for (uint32_t s = 0; s < hc; s++) {
                const float *ns = nr + (size_t)s * dim, *us = up + (size_t)s * dim;
                for (uint32_t i = 0; i < dim; i++)
                    dst[i] += (1.f / (1.f + expf(-us[i]))) * ns[i];
            }
            for (uint32_t i = 0; i < dim; i++) dst[i] *= inv_hc;
        }
    } else if (x->op == 2u) {
        uint32_t per = (x->m_tok + nth - 1u) / nth;
        uint32_t m0 = tid * per, m1 = (m0 + per < x->m_tok) ? (m0 + per) : x->m_tok;
        for (uint32_t m = m0; m < m1; m++) {
            const float *hy = x->a + (size_t)m * hcw, *br = x->b + (size_t)m * dim, *ij = x->c + (size_t)m * hc;
            float *dst = x->out + (size_t)m * hcw;
            for (uint32_t s = 0; s < hc; s++) {
                float ws = 2.f / (1.f + expf(-ij[s] * inv_hc));
                const float *hs = hy + (size_t)s * dim;
                float *ds = dst + (size_t)s * dim;
                for (uint32_t i = 0; i < dim; i++) ds[i] = hs[i] + ws * br[i];
            }
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_hyper_op(uint32_t op, uint32_t m_tok, uint32_t hc, uint32_t dim, double eps, b_lean_obj_arg a_obj, b_lean_obj_arg b_obj, b_lean_obj_arg c_obj) {
    if (!lean_is_sarray(a_obj) || !lean_is_sarray(b_obj) || !lean_is_sarray(c_obj))
        return linfer_err("hyper_op arg is not ByteArray", EINVAL);
    if (op > 5u || !m_tok || m_tok > 4096u || !hc || hc > 16u || !dim || dim > 65536u)
        return linfer_err("hyper_op shape rejected", EINVAL);
    uint64_t hcw = (uint64_t)hc * dim, md = (uint64_t)m_tok * dim, mhcw = (uint64_t)m_tok * hcw;
    uint64_t out_elems = 0;
    if (op == 0u) {
        if (!(eps > 0.0) || lean_sarray_size(a_obj) != mhcw * 4ULL || lean_sarray_size(b_obj) != hcw * 4ULL)
            return linfer_err("hyper_op(0) byte size mismatch", EINVAL);
        out_elems = mhcw;
    } else if (op == 1u) {
        if (lean_sarray_size(a_obj) != mhcw * 4ULL || lean_sarray_size(b_obj) != mhcw * 4ULL)
            return linfer_err("hyper_op(1) byte size mismatch", EINVAL);
        out_elems = md;
    } else if (op == 2u) {
        if (lean_sarray_size(a_obj) != mhcw * 4ULL || lean_sarray_size(b_obj) != md * 4ULL ||
            lean_sarray_size(c_obj) != (uint64_t)m_tok * hc * 4ULL)
            return linfer_err("hyper_op(2) byte size mismatch", EINVAL);
        out_elems = mhcw;
    } else if (op == 3u) {
        if (lean_sarray_size(a_obj) != md * 4ULL) return linfer_err("hyper_op(3) byte size mismatch", EINVAL);
        out_elems = md;
    } else if (op == 4u) {
        if (lean_sarray_size(a_obj) != md * 4ULL || lean_sarray_size(b_obj) != md * 4ULL)
            return linfer_err("hyper_op(4) byte size mismatch", EINVAL);
        out_elems = md;
    } else {
        if (lean_sarray_size(a_obj) != mhcw * 4ULL || lean_sarray_size(b_obj) != md * 4ULL)
            return linfer_err("hyper_op(5) byte size mismatch", EINVAL);
        out_elems = mhcw;
    }
    size_t out_bytes = (size_t)(out_elems * 4ULL);
    lean_object *out_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    const float *a = (const float *)lean_sarray_cptr(a_obj), *b = (const float *)lean_sarray_cptr(b_obj);
    const float *c = (const float *)lean_sarray_cptr(c_obj);
    float *out = (float *)lean_sarray_cptr(out_ba);
    if (op <= 2u) {
        HyperOpCtx ctx = { op, m_tok, hc, dim, (float)eps, a, b, c, out };
        par_run((op == 0u) ? (m_tok * hc) : m_tok, hyper_op_par, &ctx);
    } else if (op == 3u) {
        float inv_hc = 1.f / (float)hc;
        for (size_t i = 0; i < (size_t)md; i++) { float v = a[i] * inv_hc; out[i] = v / (1.f + expf(-v)); }
    } else if (op == 4u) {
        for (size_t i = 0; i < (size_t)md; i++) { float g = a[i]; out[i] = (g / (1.f + expf(-g))) * b[i]; }
    } else {
        for (uint32_t m = 0; m < m_tok; m++)
            for (uint32_t s = 0; s < hc; s++)
                for (uint32_t i = 0; i < dim; i++)
                    out[((size_t)m * hc + s) * dim + i] = a[((size_t)m * hc + s) * dim + i] + b[(size_t)m * dim + i];
    }
    return lean_io_result_mk_ok(out_ba);
}

typedef struct {
    uint32_t m_tok, ch, ker, dil, silu, hist_need, h_steps;
    const float *hist, *x, *w;
    float *out;
} Conv1dCtx;

static inline float conv_seq_at(const Conv1dCtx *c, uint32_t t, uint32_t col) {
    if (t < c->hist_need) {
        if (t + c->h_steps < c->hist_need) return 0.f;
        return c->hist[(size_t)(t + c->h_steps - c->hist_need) * c->ch + col];
    }
    return c->x[(size_t)(t - c->hist_need) * c->ch + col];
}

static void conv1d_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const Conv1dCtx *c = (const Conv1dCtx *)vctx;
    uint32_t per = (c->ch + nth - 1u) / nth;
    uint32_t c0 = tid * per, c1 = (c0 + per < c->ch) ? (c0 + per) : c->ch;
    for (uint32_t m = 0; m < c->m_tok; m++) {
        uint32_t cur = c->hist_need + m;
        float *dst = c->out + (size_t)m * c->ch;
        for (uint32_t col = c0; col < c1; col++) {
            const float *wc = c->w + (size_t)col * c->ker;
            float acc = 0.f;
            for (uint32_t k = 0; k < c->ker; k++)
                acc += conv_seq_at(c, cur - (c->ker - 1u - k) * c->dil, col) * wc[k];
            dst[col] = c->silu ? (acc / (1.f + expf(-acc))) : acc;
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_causal_conv1d(uint32_t m_tok, uint32_t ch, uint32_t ker, uint32_t dil, uint32_t silu, b_lean_obj_arg hist_obj, b_lean_obj_arg x_obj, b_lean_obj_arg w_obj) {
    if (!lean_is_sarray(hist_obj) || !lean_is_sarray(x_obj) || !lean_is_sarray(w_obj))
        return linfer_err("causal_conv1d arg is not ByteArray", EINVAL);
    if (!m_tok || m_tok > 4096u || !ch || ch > 65536u || !ker || ker > 16u || !dil || dil > 16u)
        return linfer_err("causal_conv1d shape rejected", EINVAL);
    uint64_t row_b = (uint64_t)ch * 4ULL, h_b = lean_sarray_size(hist_obj);
    if (h_b % row_b != 0ULL || (h_b / row_b) > 256ULL)
        return linfer_err("causal_conv1d hist size rejected", EINVAL);
    if (lean_sarray_size(x_obj) != (uint64_t)m_tok * row_b || lean_sarray_size(w_obj) != (uint64_t)ch * ker * 4ULL)
        return linfer_err("causal_conv1d x/w byte size mismatch", EINVAL);
    uint32_t hist_need = (ker - 1u) * dil, h_steps = (uint32_t)(h_b / row_b);
    size_t out_bytes = (size_t)((uint64_t)(m_tok + hist_need) * row_b);
    lean_object *out_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    float *out = (float *)lean_sarray_cptr(out_ba), *nhist = out + (size_t)m_tok * ch;
    Conv1dCtx ctx = { m_tok, ch, ker, dil, silu ? 1u : 0u, hist_need, h_steps,
                      (const float *)lean_sarray_cptr(hist_obj), (const float *)lean_sarray_cptr(x_obj),
                      (const float *)lean_sarray_cptr(w_obj), out };
    par_run((ch >= 256u) ? (ch / 64u) : 1u, conv1d_par, &ctx);
    for (uint32_t t = 0; t < hist_need; t++) {
        uint32_t st = m_tok + t;
        for (uint32_t col = 0; col < ch; col++) nhist[(size_t)t * ch + col] = conv_seq_at(&ctx, st, col);
    }
    return lean_io_result_mk_ok(out_ba);
}

typedef struct {
    const LinferBank *b_gu, *b_dn;
    uint64_t gu_off, dn_off, gu_one, dn_one;
    uint32_t fmt_tag, cdsp_fmt, bits, gb, pb, tst, do_fwht, h_dim, ei, num_active;
    float offset;
    const uint32_t *active_eids, *hit_off, *hit_m;
    const int8_t *xq_in;
    const float *xs_in, *bias_in;
    float *hit_dn_out;
    int err_rc;
    uint32_t next_ai;
} MoeRoutedCtx;

/* At most eight ways per set. Conflicting in-flight requests use private
   scratch instead of blocking or observing a partially populated entry. */
static ExpertSlot *moe_cache_claim(const MoeRoutedCtx *c, uint64_t gu, uint64_t dn, int *hit) {
    ExpertCache *a = c->b_gu->cache;
    *hit = 0;
    if (!a) return NULL;
    ExpertSlot *best = NULL;
    pthread_mutex_lock(&g_bank_mu);
    if (c->b_dn->paged && c->gu_one == a->gu_bytes && c->dn_one == a->dn_bytes) {
        size_t sets = (a->stats[0] + 7) / 8;
        for (size_t i = (gu / a->gu_bytes) % sets; i < a->stats[0]; i += sets) {
            ExpertSlot *s = &a->slots[i];
            if (s->down == c->b_dn && s->gen == c->b_dn->gen && s->gu_off == gu && s->dn_off == dn) {
                best = s->busy ? NULL : s;
                *hit = best != NULL;
                break;
            }
            if (!s->busy && (!best || !s->down || (best->down && s->recent < best->recent))) best = s;
        }
        /* During wide prefill sweeps where one layer's working set exceeds half
           the multi-layer bank cache, serve hits and fill empty cold slots
           without churning occupied slots in cyclic order. */
        if (!*hit && best && best->down && (size_t)c->num_active * 2u > a->stats[0]) best = NULL;
    }
    if (!best) {
        a->stats[4]++;
    } else {
        if (*hit) {
            a->stats[1]++;
            a->stats[5] += a->gu_bytes + a->dn_bytes;
        } else {
            a->stats[2]++;
            if (best->down) a->stats[3]++;
        }
        *best = (ExpertSlot){ c->b_dn, c->b_dn->gen, 1, gu, dn, ++a->clock };
    }
    pthread_mutex_unlock(&g_bank_mu);
    return best;
}

static void moe_cache_release(ExpertSlot *s, int valid) {
    pthread_mutex_lock(&g_bank_mu);
    if (!valid) s->down = NULL;
    s->busy = 0;
    pthread_mutex_unlock(&g_bank_mu);
}

/* Private to a worker invocation, reused for all its active experts. */
static uint8_t *moe_weight_scratch(size_t len) {
#if defined(__linux__) && defined(O_DIRECT)
    if (len % LINFER_PAGE == 0) {
        void *ptr = NULL;
        if (posix_memalign(&ptr, LINFER_PAGE, len) == 0) return ptr;
    }
#endif
    return malloc(len);
}

static int moe_read_expert(const LinferBank *bank, uint64_t off, uint8_t *dst, size_t len) {
    if (bank->file_size > (uint64_t)INT64_MAX - 4095ULL) return EOVERFLOW;
    if (bank->file_off > bank->file_size || bank->byte_len > bank->file_size - bank->file_off ||
        off > bank->byte_len || len > bank->byte_len - off) return EIO;
    uint64_t pos = bank->file_off + off;
#if defined(__linux__) && defined(O_DIRECT)
    /* Only exclusively leased RAM can be the direct destination, never rpcmem or Lean arrays. */
    if ((pos | (uintptr_t)dst | len) % LINFER_PAGE == 0) {
        while (len) {
            size_t ask = len < (4u << 20) ? len : (4u << 20);
            ssize_t n = pread(bank->fd, dst, ask, (off_t)pos);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) return errno;
            if (n == 0) return EIO;
            pos += (size_t)n;
            dst += n;
            len -= (size_t)n;
            if (len % LINFER_PAGE != 0) break; /* short read left an unaligned suffix */
        }
        if (!len) return 0;
    }
#endif
    return odirect_read_span(bank->fd, pos, bank->file_size, dst, len);
}

/* Private activation storage for one Qwen4 decode hit. The completed
   gate/up projection doubles as quantization work space after SwiGLU. */
enum { MOE_LOCAL_EI = 512 };
typedef struct {
    float f[3 * MOE_LOCAL_EI + 2 * (MOE_LOCAL_EI / 64)];
    int8_t q[MOE_LOCAL_EI];
} MoeLocalScratch;
_Static_assert(sizeof(MoeLocalScratch) <= 12 * 1024, "MoE worker stack budget");

static void moe_routed_par(const void *vctx, uint32_t tid, uint32_t nth) {
    MoeRoutedCtx *c = (MoeRoutedCtx *)vctx;
    int steal = nth > 1u;
    uint32_t per = (c->num_active + nth - 1u) / nth;
    uint32_t a0 = steal ? 0u : (tid * per);
    uint32_t a1 = steal ? c->num_active : ((a0 + per < c->num_active) ? (a0 + per) : c->num_active);
    if (a0 >= a1) return;
    uint32_t gu_rows = 2u * c->ei, ct_h = c->h_dim >> 6, ct_ei = c->ei >> 6;
    uint32_t max_hm = 0;
    for (uint32_t ai = a0; ai < a1; ai++) {
        uint32_t eid = c->active_eids[ai], hm = c->hit_off[eid + 1u] - c->hit_off[eid];
        if (hm > max_hm) max_hm = hm;
    }
    if (max_hm == 0u) return;
    uint8_t *gu_tmp = NULL, *dn_tmp = NULL;
    MoeLocalScratch local;
    float *gu_y = local.f;
    int8_t *mid_xq = local.q;
    void *heap = NULL;
    size_t gather = max_hm > 1 ? max_hm : 0;
    if (gather || c->ei > MOE_LOCAL_EI) {
        /* FFI bounds both channel counts by 16384. Compute the combined
           float and byte regions in uint64_t before narrowing any offsets. */
        uint64_t nf = (uint64_t)max_hm * (3u * c->ei + 2u * ct_ei) + (uint64_t)gather * 2u * ct_h;
        uint64_t nq = (uint64_t)max_hm * c->ei + (uint64_t)gather * c->h_dim;
        if (nq > PTRDIFF_MAX || nf > (PTRDIFF_MAX - nq) / sizeof(float)) {
            __atomic_store_n(&c->err_rc, EOVERFLOW, __ATOMIC_RELAXED);
            return;
        }
        heap = malloc((size_t)(nf * sizeof(float) + nq));
        if (!heap) {
            __atomic_store_n(&c->err_rc, ENOMEM, __ATOMIC_RELAXED);
            return;
        }
        gu_y = (float *)heap;
        mid_xq = (int8_t *)(gu_y + nf);
    }
    float *mid_f = gu_y + (size_t)max_hm * gu_rows;
    float *mid_xs = mid_f + (size_t)max_hm * c->ei;
    float *mid_bs = mid_xs + (size_t)max_hm * ct_ei;
    float *sub_xs = mid_bs + (size_t)max_hm * ct_ei;
    float *sub_bs = sub_xs + gather * ct_h;
    int8_t *sub_xq = mid_xq + (size_t)max_hm * c->ei;
    for (uint32_t cur = a0; ; ) {
        uint32_t ai = steal ? __atomic_fetch_add(&c->next_ai, 1u, __ATOMIC_RELAXED) : cur++;
        if (ai >= a1 || (steal && __atomic_load_n(&c->err_rc, __ATOMIC_RELAXED) != 0)) break;
        uint32_t eid = c->active_eids[ai], h0 = c->hit_off[eid], hm = c->hit_off[eid + 1u] - h0;
        uint64_t gu = c->gu_off + (uint64_t)eid * c->gu_one;
        uint64_t dn = c->dn_off + (uint64_t)eid * c->dn_one;
        int hit;
        ExpertSlot *slot = moe_cache_claim(c, gu, dn, &hit);
        uint8_t *gu_w, *dn_w;
        if (slot) {
            ExpertCache *a = c->b_gu->cache;
            gu_w = (uint8_t *)a + a->payload + (size_t)(slot - a->slots) * a->stride;
            dn_w = gu_w + a->dn_start;
        } else {
            if (c->b_gu->paged && !gu_tmp) gu_tmp = moe_weight_scratch((size_t)c->gu_one);
            if (c->b_dn->paged && !dn_tmp) dn_tmp = moe_weight_scratch((size_t)c->dn_one);
            gu_w = c->b_gu->paged ? gu_tmp : c->b_gu->ptr + gu;
            dn_w = c->b_dn->paged ? dn_tmp : c->b_dn->ptr + dn;
        }
        int rc = gu_w && dn_w ? 0 : ENOMEM;
        if (!rc && !hit && c->b_gu->paged) rc = moe_read_expert(c->b_gu, gu, gu_w, (size_t)c->gu_one);
        if (!rc && !hit && c->b_dn->paged) rc = moe_read_expert(c->b_dn, dn, dn_w, (size_t)c->dn_one);
        if (rc) {
            if (slot) moe_cache_release(slot, 0);
            __atomic_store_n(&c->err_rc, rc, __ATOMIC_RELAXED);
            break;
        }

        HostGemmCtx g_gu = { c->fmt_tag, c->cdsp_fmt, c->bits, c->gb, c->pb, c->tst, hm, gu_rows, c->h_dim, ct_h,
                             gu_w, NULL, sub_xs, sub_bs, sub_xq, gu_y };
        if (hm == 1) {
            /* The quantized input is immutable until all workers join. */
            size_t tile = (size_t)c->hit_m[h0] * ct_h;
            g_gu.xq_all = c->xq_in + tile * 64u;
            g_gu.xs_all = c->xs_in + tile;
            g_gu.bias_all = c->bias_in + tile;
        } else {
            for (uint32_t k = 0; k < hm; k++) {
                uint32_t m = c->hit_m[h0 + k];
                memcpy(sub_xq + (size_t)k * c->h_dim, c->xq_in + (size_t)m * c->h_dim, c->h_dim);
                memcpy(sub_xs + (size_t)k * ct_h, c->xs_in + (size_t)m * ct_h, (size_t)ct_h * sizeof(float));
                memcpy(sub_bs + (size_t)k * ct_h, c->bias_in + (size_t)m * ct_h, (size_t)ct_h * sizeof(float));
            }
        }
        host_gemm_par(&g_gu, 0u, 1u);
        for (uint32_t k = 0; k < hm; k++) {
            const float *gy = gu_y + (size_t)k * gu_rows;
            float *mf = mid_f + (size_t)k * c->ei;
            for (uint32_t i = 0; i < c->ei; i++) {
                float g = gy[i]; mf[i] = (g / (1.f + expf(-g))) * gy[c->ei + i];
            }
        }
        quant_act_tiles(mid_f, hm, c->ei, c->do_fwht, c->offset, mid_xq, mid_xs, mid_bs, gu_y);
        HostGemmCtx g_dn = { c->fmt_tag, c->cdsp_fmt, c->bits, c->gb, c->pb, c->tst, hm, c->h_dim, c->ei, ct_ei,
                             dn_w, NULL, mid_xs, mid_bs, mid_xq, c->hit_dn_out + (size_t)h0 * c->h_dim };
        host_gemm_par(&g_dn, 0u, 1u);
        if (slot) moe_cache_release(slot, 1);
    }
    free(gu_tmp); free(dn_tmp); free(heap);
}

/* Qwen4 routed experts. One serialized 12 MiB staging area per live FastRPC
   session batches up to 8 active expert pairs per Method 2 cmd=3 invoke while
   retaining the 4 MiB per-pair ceiling (3,244,032 bytes for HQ8 at 2048x512). */
enum { MOE_RPC_BYTES = 12 << 20, MOE_RPC_SINGLE = 4 << 20, MOE_RPC_DIM = 4096,
       MOE_RPC_BATCH = 8, MOE_RPC_DESC_BYTES = MOE_RPC_BATCH * (int)sizeof(MoePairDesc) };
typedef struct {
    uint64_t handle, submitted[2], completed[2], pairs, hits, staged_bytes;
    uint8_t *base;
    void *io;
    int failed;
} MoeRpc;
static pthread_mutex_t moe_rpc_mu = PTHREAD_MUTEX_INITIALIZER;
static MoeRpc moe_rpc;

/* Called under moe_rpc_mu. Never acquire it from inside rpc_mu. */
static void moe_rpc_drop(void) {
    MoeRpc *s = &moe_rpc;
    if (!s->handle) return;
    fprintf(stderr, "[cdsp-experts] gu_submitted=%llu gu_completed=%llu dn_submitted=%llu "
            "dn_completed=%llu pairs=%llu token_hits=%llu staged_bytes=%llu error=%d\n",
            (unsigned long long)s->submitted[0], (unsigned long long)s->completed[0],
            (unsigned long long)s->submitted[1], (unsigned long long)s->completed[1],
            (unsigned long long)s->pairs, (unsigned long long)s->hits,
            (unsigned long long)s->staged_bytes, s->failed);
    if (s->base) g_rpcmem_free(s->base);
    free(s->io);
    *s = (MoeRpc){0};
}

typedef struct {
    const MoeRoutedCtx *c;
    uint8_t *io0;
    uint32_t w0, cnt, next_k;
    ExpertSlot *slots[MOE_RPC_BATCH];
    void *tmp[MOE_RPC_BATCH];
    const uint8_t *gu_src[MOE_RPC_BATCH], *dn_src[MOE_RPC_BATCH];
    int rc[MOE_RPC_BATCH];
} MoePrefetchCtx;

static void moe_rpc_prefetch_par(const void *vctx, uint32_t tid, uint32_t nth) {
    (void)tid; (void)nth;
    MoePrefetchCtx *p = (MoePrefetchCtx *)vctx;
    const MoeRoutedCtx *c = p->c;
    for (;;) {
        uint32_t k = __atomic_fetch_add(&p->next_k, 1u, __ATOMIC_RELAXED);
        if (k >= p->cnt) break;
        uint32_t eid = c->active_eids[p->w0 + k];
        uint64_t gu = c->gu_off + (uint64_t)eid * c->gu_one;
        uint64_t dn = c->dn_off + (uint64_t)eid * c->dn_one;
        if (gu > c->b_gu->byte_len || c->gu_one > c->b_gu->byte_len - gu ||
            dn > c->b_dn->byte_len || c->dn_one > c->b_dn->byte_len - dn) {
            p->rc[k] = EINVAL;
            continue;
        }
        int hit = 0, rc = 0;
        ExpertSlot *slot = moe_cache_claim(c, gu, dn, &hit);
        uint8_t *gu_w = NULL, *dn_w = NULL;
        if (slot) {
            ExpertCache *a = c->b_gu->cache;
            gu_w = (uint8_t *)a + a->payload + (size_t)(slot - a->slots) * a->stride;
            dn_w = gu_w + a->dn_start;
        } else {
            uint8_t *buf = NULL;
            if (c->b_gu->paged || c->b_dn->paged) {
                if (k == 0u && p->io0) buf = p->io0;
                else {
                    rc = posix_memalign(&p->tmp[k], LINFER_PAGE, (size_t)(c->gu_one + c->dn_one));
                    if (!rc) buf = (uint8_t *)p->tmp[k];
                }
            }
            if (!rc) {
                gu_w = c->b_gu->paged ? buf : (c->b_gu->ptr + gu);
                dn_w = c->b_dn->paged ? (buf + c->gu_one) : (c->b_dn->ptr + dn);
            }
        }
        if (!rc && !hit && c->b_gu->paged) rc = moe_read_expert(c->b_gu, gu, gu_w, (size_t)c->gu_one);
        if (!rc && !hit && c->b_dn->paged) rc = moe_read_expert(c->b_dn, dn, dn_w, (size_t)c->dn_one);
        if (rc && slot) {
            moe_cache_release(slot, 0);
            slot = NULL;
        }
        p->slots[k] = slot;
        p->gu_src[k] = gu_w;
        p->dn_src[k] = dn_w;
        p->rc[k] = rc;
    }
}

static int rpc_moe_batch(const MoeRoutedCtx *c, uint8_t *weights, uint32_t aligned_bytes,
                         const MoePairDesc *descs, const uint32_t *out_pos,
                         uint32_t n_desc, uint32_t tot_y, const float *input,
                         const uint32_t *x_tok_idx, uint32_t x_rows) {
    MoeRpc *s = &moe_rpc;
    if (!n_desc || n_desc > MOE_RPC_BATCH || !tot_y || tot_y > MOE_RPC_BATCH ||
        aligned_bytes > BR_LIMIT - BR_EXTRA) return -EINVAL;
    uint8_t *base = weights - BR_CTRL;
    DoorbellState *db = (DoorbellState *)base;
    s->submitted[0] += n_desc;
    s->submitted[1] += n_desc;
    pthread_mutex_lock(&rpc_mu);
    uint32_t h = c->h_dim;
    float *x_win = (float *)(weights + aligned_bytes + MOE_RPC_DESC_BYTES);
    for (uint32_t j = 0; j < x_rows; ++j)
        memcpy(x_win + (size_t)j * h, input + (size_t)x_tok_idx[j] * h, h * sizeof(float));
    uint32_t seq = db->done_seq + 1u;
    db->magic = 0x4C494E46u;
    db->cmd = 3u;
    db->pad[0] = n_desc;
    db->pad[1] = tot_y;
    db->fmt = c->cdsp_fmt;
    db->rows = c->h_dim;
    db->cols = c->ei;
    db->had_block = c->do_fwht ? 64u : 0u;
    db->w_off = aligned_bytes;
    db->x_off = aligned_bytes + MOE_RPC_DESC_BYTES;
    db->y_off = aligned_bytes + BR_VECTOR;
    memcpy(weights + aligned_bytes, descs, (size_t)n_desc * sizeof(MoePairDesc));
    __atomic_store_n(&db->seq, seq, __ATOMIC_RELEASE);
    int rc = -EINVAL;
#if defined(__GLIBC__) && defined(__linux__)
    if (bridge_path) {
        for (unsigned i = 0; i < BR_SLOTS; ++i) {
            if (maps[i] != base || s->handle != bridge_handle) continue;
            BridgeMsg m = {.op = BR_STEP, .slot = i};
            rc = exchange(&m, NULL);
            break;
        }
    } else
#endif
    rc = bridge_step(g_invoke, s->handle, base, aligned_bytes + BR_EXTRA);
    if (!rc && __atomic_load_n(&db->done_seq, __ATOMIC_ACQUIRE) != seq) rc = -EIO;
    if (!rc) rc = (int)db->rc;
    if (!rc) {
        const float *y_src = (const float *)(weights + aligned_bytes + BR_VECTOR);
        for (uint32_t d = 0; d < n_desc; ++d) {
            memcpy(c->hit_dn_out + (size_t)out_pos[d] * c->h_dim,
                   y_src + (size_t)descs[d].y_row * c->h_dim,
                   (size_t)descs[d].mb * c->h_dim * sizeof(float));
        }
    }
    pthread_mutex_unlock(&rpc_mu);
    if (!rc) {
        s->completed[0] += n_desc;
        s->completed[1] += n_desc;
        s->hits += tot_y;
    }
    return rc;
}

static int moe_routed_cdsp(uint64_t handle, const MoeRoutedCtx *c, const float *input) {
    if (!handle || c->ei > MOE_RPC_DIM || c->h_dim > MOE_RPC_DIM ||
        c->gu_one > MOE_RPC_SINGLE || c->dn_one > MOE_RPC_SINGLE - c->gu_one) return EINVAL;
    if (cdsp_bind() || !g_rpcmem_alloc || !g_rpcmem_free || !g_invoke) return ENODEV;
    pthread_mutex_lock(&moe_rpc_mu);
    MoeRpc *s = &moe_rpc;
    if (s->handle && s->handle != handle) {
        pthread_mutex_unlock(&moe_rpc_mu);
        return EBUSY;
    }
    if (!s->handle) s->handle = handle;
    int direct = (c->b_gu == c->b_dn) && c->b_gu->is_rpcmem;
    if (!s->failed && c->num_active > 0u) {
        if (direct) {
            if (c->b_gu->byte_len > BR_LIMIT - BR_EXTRA || c->b_gu->paged) s->failed = EINVAL;
        } else {
            if (!s->base) {
                s->base = g_rpcmem_alloc(25, 1, MOE_RPC_BYTES + BR_EXTRA);
                if (!s->base) s->failed = ENOMEM;
                else memset(s->base, 0, BR_CTRL);
            }
            if (!s->failed && (c->b_gu->paged || c->b_dn->paged) && !c->b_gu->cache && !s->io)
                s->failed = posix_memalign(&s->io, LINFER_PAGE, MOE_RPC_SINGLE);
        }
    }
    uint32_t pair_bytes = (uint32_t)(c->gu_one + c->dn_one);
    uint8_t *weights = direct ? c->b_gu->ptr : (s->base ? s->base + BR_CTRL : NULL);
    uint32_t aligned_bytes = direct ? (uint32_t)((c->b_gu->byte_len + 4095u) & ~4095ULL) : MOE_RPC_BYTES;
    for (uint32_t w0 = 0; !s->failed && w0 < c->num_active; w0 += MOE_RPC_BATCH) {
        uint32_t cnt = (c->num_active - w0 < MOE_RPC_BATCH) ? (c->num_active - w0) : MOE_RPC_BATCH;
        MoePrefetchCtx p = { .c = c, .io0 = (uint8_t *)s->io, .w0 = w0, .cnt = cnt, .next_k = 0u };
        if (!direct) par_run_ext(cnt, (c->b_gu->paged || c->b_dn->paged), moe_rpc_prefetch_par, &p);
        MoePairDesc descs[MOE_RPC_BATCH];
        uint32_t out_pos[MOE_RPC_BATCH];
        uint32_t n_desc = 0u, x_rows = 0u, y_rows = 0u, staged_used = 0u, rel_begin = 0u;
        int shared_m = -1, shared_xr = 0, rc = 0;
        uint32_t x_tok_idx[MOE_RPC_BATCH];
        for (uint32_t k = 0; !rc && k < cnt; ++k) {
            uint32_t eid = c->active_eids[w0 + k];
            uint32_t h0 = c->hit_off[eid], end = c->hit_off[eid + 1u], hm = end - h0;
            uint32_t first_mb = hm < MOE_RPC_BATCH ? hm : MOE_RPC_BATCH;
            if (!direct && p.rc[k]) {
                if (n_desc > 0u) {
                    rc = rpc_moe_batch(c, weights, aligned_bytes, descs, out_pos, n_desc, y_rows, input, x_tok_idx, x_rows);
                    if (!rc) {
                        for (uint32_t j = rel_begin; j < k; ++j)
                            if (p.slots[j]) { moe_cache_release(p.slots[j], 1); p.slots[j] = NULL; }
                        s->pairs += (k - rel_begin);
                        rel_begin = k;
                    }
                    n_desc = 0u;
                }
                if (!rc) rc = p.rc[k];
                break;
            }
            if (n_desc > 0u && (n_desc == MOE_RPC_BATCH || y_rows + first_mb > MOE_RPC_BATCH ||
                                (!direct && staged_used + pair_bytes > MOE_RPC_BYTES))) {
                rc = rpc_moe_batch(c, weights, aligned_bytes, descs, out_pos, n_desc, y_rows, input, x_tok_idx, x_rows);
                if (rc) break;
                for (uint32_t j = rel_begin; j < k; ++j)
                    if (p.slots[j]) { moe_cache_release(p.slots[j], 1); p.slots[j] = NULL; }
                s->pairs += (k - rel_begin);
                rel_begin = k;
                n_desc = x_rows = y_rows = staged_used = 0u;
                shared_m = -1;
            }
            uint32_t gu_w_off, dn_w_off;
            if (direct) {
                uint64_t gu = c->gu_off + (uint64_t)eid * c->gu_one;
                uint64_t dn = c->dn_off + (uint64_t)eid * c->dn_one;
                if (gu > c->b_gu->byte_len || c->gu_one > c->b_gu->byte_len - gu ||
                    dn > c->b_dn->byte_len || c->dn_one > c->b_dn->byte_len - dn) { rc = EINVAL; break; }
                gu_w_off = (uint32_t)gu;
                dn_w_off = (uint32_t)dn;
            } else {
                memcpy(weights + staged_used, p.gu_src[k], (size_t)c->gu_one);
                memcpy(weights + staged_used + c->gu_one, p.dn_src[k], (size_t)c->dn_one);
                gu_w_off = staged_used;
                dn_w_off = staged_used + (uint32_t)c->gu_one;
                staged_used += pair_bytes;
                s->staged_bytes += pair_bytes;
            }
            for (uint32_t start = h0; start < end; ) {
                uint32_t mb = (end - start < MOE_RPC_BATCH) ? (end - start) : MOE_RPC_BATCH;
                if (n_desc > 0u && (n_desc == MOE_RPC_BATCH || y_rows + mb > MOE_RPC_BATCH)) {
                    rc = rpc_moe_batch(c, weights, aligned_bytes, descs, out_pos, n_desc, y_rows, input, x_tok_idx, x_rows);
                    if (rc) break;
                    for (uint32_t j = rel_begin; j < k; ++j)
                        if (p.slots[j]) { moe_cache_release(p.slots[j], 1); p.slots[j] = NULL; }
                    s->pairs += (k - rel_begin);
                    rel_begin = k;
                    n_desc = x_rows = y_rows = 0u;
                    staged_used = direct ? 0u : pair_bytes;
                    shared_m = -1;
                }
                uint32_t xr;
                if (mb == 1u && (int)c->hit_m[start] == shared_m) {
                    xr = (uint32_t)shared_xr;
                } else {
                    xr = x_rows;
                    for (uint32_t j = 0; j < mb; ++j)
                        x_tok_idx[xr + j] = c->hit_m[start + j];
                    if (mb == 1u && shared_m < 0) { shared_m = (int)c->hit_m[start]; shared_xr = (int)xr; }
                    x_rows += mb;
                }
                descs[n_desc] = (MoePairDesc){ gu_w_off, dn_w_off, (uint16_t)xr, (uint16_t)y_rows, (uint16_t)mb, 0u };
                out_pos[n_desc] = start;
                n_desc++;
                y_rows += mb;
                start += mb;
            }
        }
        if (!rc && n_desc > 0u) {
            rc = rpc_moe_batch(c, weights, aligned_bytes, descs, out_pos, n_desc, y_rows, input, x_tok_idx, x_rows);
            if (!rc) {
                for (uint32_t j = rel_begin; j < cnt; ++j)
                    if (p.slots[j]) { moe_cache_release(p.slots[j], 1); p.slots[j] = NULL; }
                s->pairs += (cnt - rel_begin);
            }
        }
        for (uint32_t j = 0; j < cnt; ++j) {
            if (p.slots[j]) moe_cache_release(p.slots[j], 0);
            free(p.tmp[j]);
        }
        if (rc) s->failed = rc;
    }
    int rc = s->failed;
    pthread_mutex_unlock(&moe_rpc_mu);
    return rc;
}

LEAN_EXPORT lean_obj_res linfer_cdsp_close(uint64_t h64) {
    if (cdsp_bind() != 0) return cdsp_miss();
    pthread_mutex_lock(&moe_rpc_mu);
#if defined(__GLIBC__) && defined(__linux__)
    /* Preserve the sticky error and counters if the caller still owns a
       mapped bank. Session close must be serialized with bank opens. */
    if (g_close == bridge_close && moe_rpc.handle == h64 && h64) {
        int busy = 0;
        pthread_mutex_lock(&rpc_mu);
        for (unsigned i = 0; i < BR_SLOTS; ++i)
            if (maps[i] && maps[i] != moe_rpc.base) busy = 1;
        pthread_mutex_unlock(&rpc_mu);
        if (busy) {
            pthread_mutex_unlock(&moe_rpc_mu);
            return cdsp_rc(-EBUSY);
        }
    }
#endif
    if (moe_rpc.handle == h64) moe_rpc_drop();
    int rc = g_close(h64);
    pthread_mutex_unlock(&moe_rpc_mu);
    if (rc) return cdsp_rc(rc);
    return lean_io_result_mk_ok(lean_box(0));
}

#ifdef LINFER_ENABLE_CUDA
#include "../cuda/moe.h"
#endif

LEAN_EXPORT lean_obj_res linfer_moe_routed(uint64_t gu_bank_id, uint64_t gu_off, uint64_t dn_bank_id, uint64_t dn_off, uint32_t fmt_tag, uint32_t had_block, uint32_t m_tok, uint32_t h_dim, uint32_t num_exp, uint32_t top_k, uint32_t ei, b_lean_obj_arg x_obj, b_lean_obj_arg rlog_obj, b_lean_obj_arg sh_out_obj, b_lean_obj_arg sh_gate_obj, uint64_t expert_cdsp) {
    if (!lean_is_sarray(x_obj) || !lean_is_sarray(rlog_obj) || !lean_is_sarray(sh_out_obj) || !lean_is_sarray(sh_gate_obj))
        return linfer_err("moe_routed arg is not ByteArray", EINVAL);
    if (fmt_tag > 3u || !m_tok || m_tok > 4096u || h_dim < 64u || h_dim > 16384u || (h_dim & 63u) ||
        !num_exp || num_exp > 1024u || !top_k || top_k > num_exp || top_k > 32u ||
        ei < 64u || ei > 16384u || (ei & 63u))
        return linfer_err("moe_routed shape rejected", EINVAL);
    if (lean_sarray_size(x_obj) != (uint64_t)m_tok * h_dim * 4ULL ||
        lean_sarray_size(rlog_obj) != (uint64_t)m_tok * num_exp * 4ULL ||
        lean_sarray_size(sh_out_obj) != (uint64_t)m_tok * h_dim * 4ULL ||
        lean_sarray_size(sh_gate_obj) != (uint64_t)m_tok * 4ULL)
        return linfer_err("moe_routed byte size mismatch", EINVAL);
    const char *opt = getenv("LINFER_CUDA_EXPERTS");
    int use_cuda = opt && strcmp(opt, "0");
    if (use_cuda && (strcmp(opt, "1") || expert_cdsp))
        return linfer_err("invalid or conflicting expert backend", EINVAL);
#ifndef LINFER_ENABLE_CUDA
    if (use_cuda) return linfer_err("CUDA experts not compiled", ENOTSUP);
#endif
    pthread_once(&g_gemm_once, gemm_init_once);
    uint32_t cdsp_fmt = 3u - fmt_tag;
    uint32_t bits = (cdsp_fmt == 0u) ? 8u : (cdsp_fmt == 1u) ? 4u : (cdsp_fmt == 2u) ? 3u : 2u;
    float offset = (cdsp_fmt == 0u) ? -128.f : (cdsp_fmt == 1u) ? -8.f : (cdsp_fmt == 2u) ? -4.f : -1.5f;
    uint32_t gb = 8u * bits, pb = 64u * gb, tst = pb + 128u, do_fwht = (had_block == 64u && fmt_tag <= 2u) ? 1u : 0u;
    uint32_t ct_h = h_dim >> 6, ct_ei = ei >> 6, gu_rows = 2u * ei;
    uint64_t gu_one = (uint64_t)(gu_rows >> 6) * ct_h * tst, dn_one = (uint64_t)ct_h * ct_ei * tst;
    LinferBank *b_gu = bank_acquire(gu_bank_id);
    if (!b_gu) return linfer_err("invalid gu_bank_id", EINVAL);
    LinferBank *b_dn = (dn_bank_id == gu_bank_id) ? b_gu : bank_acquire(dn_bank_id);
    if (!b_dn) { bank_release(b_gu); return linfer_err("invalid dn_bank_id", EINVAL); }
    if (gu_off > b_gu->byte_len || (uint64_t)num_exp * gu_one > b_gu->byte_len - gu_off ||
        dn_off > b_dn->byte_len || (uint64_t)num_exp * dn_one > b_dn->byte_len - dn_off) {
        if (b_dn != b_gu) bank_release(b_dn);
        bank_release(b_gu);
        return linfer_err("moe_routed expert slice out of bounds", EINVAL);
    }

    uint32_t tot_hits = m_tok * top_k;
    uint32_t *hit_cnt = (uint32_t *)calloc((size_t)num_exp * 3u + 1u + tot_hits, sizeof(uint32_t));
    float *hit_w = (float *)malloc(((size_t)tot_hits + (size_t)tot_hits * h_dim + (size_t)m_tok * ct_h * 2u + h_dim + num_exp) * sizeof(float));
    int8_t *xq_in = expert_cdsp ? NULL : (int8_t *)malloc((size_t)m_tok * ct_h * 64u);
    uint32_t *sel_e = (uint32_t *)malloc((size_t)tot_hits * sizeof(uint32_t));
    float *sel_w = (float *)malloc((size_t)tot_hits * sizeof(float));
    if (!hit_cnt || !hit_w || (!expert_cdsp && !xq_in) || !sel_e || !sel_w) {
        free(hit_cnt); free(hit_w); free(xq_in); free(sel_e); free(sel_w);
        if (b_dn != b_gu) bank_release(b_dn);
        bank_release(b_gu);
        return linfer_err("moe_routed scratch alloc failed", ENOMEM);
    }
    uint32_t *hit_off = hit_cnt + num_exp, *active_eids = hit_off + num_exp + 1u, *hit_m = active_eids + num_exp;
    float *hit_dn_out = hit_w + tot_hits, *xs_in = hit_dn_out + (size_t)tot_hits * h_dim;
    float *bias_in = xs_in + (size_t)m_tok * ct_h, *x_work = bias_in + (size_t)m_tok * ct_h, *probs = x_work + h_dim;

    const float *x_in = (const float *)lean_sarray_cptr(x_obj), *rlog = (const float *)lean_sarray_cptr(rlog_obj);
    const float *sh_o = (const float *)lean_sarray_cptr(sh_out_obj), *sh_g = (const float *)lean_sarray_cptr(sh_gate_obj);
    if (!expert_cdsp) quant_act_tiles(x_in, m_tok, h_dim, do_fwht, offset, xq_in, xs_in, bias_in, x_work);

    for (uint32_t m = 0; m < m_tok; m++) {
        const float *rl = rlog + (size_t)m * num_exp;
        float mx = -1.0e30f, psum = 0.f;
        for (uint32_t e = 0; e < num_exp; e++) if (rl[e] > mx) mx = rl[e];
        for (uint32_t e = 0; e < num_exp; e++) { float p = expf(rl[e] - mx); probs[e] = p; psum += p; }
        float inv_p = (psum > 0.f) ? (1.f / psum) : 0.f;
        for (uint32_t e = 0; e < num_exp; e++) probs[e] *= inv_p;
        float wsum = 0.f;
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t be = 0u; float bp = -1.f;
            for (uint32_t e = 0; e < num_exp; e++) if (probs[e] > bp) { bp = probs[e]; be = e; }
            sel_e[(size_t)m * top_k + k] = be; sel_w[(size_t)m * top_k + k] = bp;
            wsum += bp; probs[be] = -2.f; hit_cnt[be]++;
        }
        float inv_w = (wsum > 0.f) ? (1.f / wsum) : 0.f;
        for (uint32_t k = 0; k < top_k; k++) sel_w[(size_t)m * top_k + k] *= inv_w;
    }
    uint32_t num_active = 0u;
    hit_off[0] = 0u;
    for (uint32_t e = 0; e < num_exp; e++) {
        hit_off[e + 1u] = hit_off[e] + hit_cnt[e];
        if (hit_cnt[e] > 0u) active_eids[num_active++] = e;
        hit_cnt[e] = hit_off[e];
    }
    for (uint32_t m = 0; m < m_tok; m++) {
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t e = sel_e[(size_t)m * top_k + k], pos = hit_cnt[e]++;
            hit_m[pos] = m; hit_w[pos] = sel_w[(size_t)m * top_k + k];
        }
    }
    MoeRoutedCtx mctx = { b_gu, b_dn, gu_off, dn_off, gu_one, dn_one, fmt_tag, cdsp_fmt, bits, gb, pb, tst,
                          do_fwht, h_dim, ei, num_active, offset, active_eids, hit_off, hit_m,
                          xq_in, xs_in, bias_in, hit_dn_out, 0, 0u };
    if (expert_cdsp) mctx.err_rc = moe_routed_cdsp(expert_cdsp, &mctx, x_in);
#ifdef LINFER_ENABLE_CUDA
    else if (use_cuda) mctx.err_rc = moe_routed_cuda(&mctx, gu_bank_id, dn_bank_id, num_exp, m_tok, tot_hits);
#endif
    else par_run_ext(num_active, (b_gu->paged || b_dn->paged), moe_routed_par, &mctx);
    if (b_dn != b_gu) bank_release(b_dn);
    bank_release(b_gu);
    if (mctx.err_rc != 0) {
        int err = mctx.err_rc;
        free(hit_cnt); free(hit_w); free(xq_in); free(sel_e); free(sel_w);
        if (expert_cdsp) return linfer_err("CDSP expert dispatch failed", err);
        if (use_cuda) return linfer_err("CUDA expert dispatch failed", err);
        return linfer_err("moe_routed expert read/alloc failed", err);
    }

    size_t out_bytes = (size_t)m_tok * h_dim * 4u;
    lean_object *y_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    float *y_out = (float *)lean_sarray_cptr(y_ba);
    for (uint32_t m = 0; m < m_tok; m++) {
        float g = 1.f / (1.f + expf(-sh_g[m]));
        const float *so = sh_o + (size_t)m * h_dim;
        float *yo = y_out + (size_t)m * h_dim;
        for (uint32_t i = 0; i < h_dim; i++) yo[i] = g * so[i];
    }
    for (uint32_t ai = 0; ai < num_active; ai++) {
        uint32_t e = active_eids[ai];
        for (uint32_t p = hit_off[e]; p < hit_off[e + 1u]; p++) {
            float ew = hit_w[p];
            float *yo = y_out + (size_t)hit_m[p] * h_dim;
            const float *dn_y = hit_dn_out + (size_t)p * h_dim;
            for (uint32_t i = 0; i < h_dim; i++) yo[i] += ew * dn_y[i];
        }
    }
    free(hit_cnt); free(hit_w); free(xq_in); free(sel_e); free(sel_w);
    return lean_io_result_mk_ok(y_ba);
}
