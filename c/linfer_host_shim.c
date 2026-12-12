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
#include <unistd.h>

#define LINFER_PAGE 4096u
#define LINFER_MAX_READ (1u << 20)
#define LINFER_MAX_BANKS 32u
#define LINFER_MAX_THREADS 16u

static lean_obj_res linfer_err(const char *what, int e) {
    char msg[128];
    snprintf(msg, sizeof msg, "linfer_host_shim: %s (errno %d)", what, e);
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

LEAN_EXPORT lean_obj_res linfer_odirect_open(b_lean_obj_arg path) {
    if (strlen(lean_string_cstr(path)) + 1 != lean_string_size(path))
        return linfer_err("path contains a NUL byte", EINVAL);
#ifdef O_DIRECT
    int fd = open(lean_string_cstr(path), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) return linfer_err("open(O_DIRECT) failed", errno);
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)fd));
#else
    (void)path;
    return linfer_err("O_DIRECT unsupported on this platform", ENOTSUP);
#endif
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
#ifdef O_DIRECT
    int fd = open(s, O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC, 0600);
    if (fd < 0) return linfer_err("open(O_RDWR|O_DIRECT) failed", errno);
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)fd));
#else
    (void)path;
    return linfer_err("O_DIRECT unsupported on this platform", ENOTSUP);
#endif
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
static pthread_cond_t g_par_done_cv = PTHREAD_COND_INITIALIZER;
static pthread_t g_par_tids[LINFER_MAX_THREADS];
static uint32_t g_par_init, g_par_workers, g_par_ready, g_par_gen, g_par_rem, g_par_active_nth;
static linfer_par_fn g_par_fn;
static const void *g_par_ctx;

static void *par_worker_loop(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    pthread_mutex_lock(&g_par_mu);
    uint32_t seen = 0u;
    if (++g_par_ready == g_par_workers) pthread_cond_signal(&g_par_done_cv);
    for (;;) {
        while (g_par_gen == seen) pthread_cond_wait(&g_par_work_cv, &g_par_mu);
        seen = g_par_gen;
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
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 1) return 1u;
    return (n > (long)LINFER_MAX_THREADS) ? LINFER_MAX_THREADS : (uint32_t)n;
}

static void par_run(uint32_t want_nth, linfer_par_fn fn, const void *ctx) {
    uint32_t hw = par_hw_threads();
    if (want_nth <= 1u || hw <= 1u) { fn(ctx, 0u, 1u); return; }
    if (want_nth > hw) want_nth = hw;
    pthread_mutex_lock(&g_par_call_mu);
    pthread_mutex_lock(&g_par_mu);
    if (!g_par_init) {
        uint32_t spawned = 0u;
        for (uint32_t t = 1u; t < hw; t++) {
            if (pthread_create(&g_par_tids[t], NULL, par_worker_loop, (void *)(uintptr_t)(spawned + 1u)) == 0)
                spawned++;
            else break;
        }
        g_par_workers = spawned;
        while (g_par_ready < spawned) pthread_cond_wait(&g_par_done_cv, &g_par_mu);
        g_par_init = 1u;
    }
    uint32_t nth = (want_nth <= g_par_workers + 1u) ? want_nth : (g_par_workers + 1u);
    if (nth <= 1u) {
        pthread_mutex_unlock(&g_par_mu);
        pthread_mutex_unlock(&g_par_call_mu);
        fn(ctx, 0u, 1u);
        return;
    }
    g_par_fn = fn;
    g_par_ctx = ctx;
    g_par_active_nth = nth;
    g_par_rem = g_par_workers;
    g_par_gen++;
    pthread_cond_broadcast(&g_par_work_cv);
    pthread_mutex_unlock(&g_par_mu);
    fn(ctx, 0u, nth);
    pthread_mutex_lock(&g_par_mu);
    while (g_par_rem > 0u) pthread_cond_wait(&g_par_done_cv, &g_par_mu);
    pthread_mutex_unlock(&g_par_mu);
    pthread_mutex_unlock(&g_par_call_mu);
}

/* === Host FastRPC: dlopen("libcdsprpc.so") === */
typedef struct { void *pv; size_t nLen; } cdsp_buf;
typedef union { cdsp_buf buf; uint32_t h; uint64_t h64; } cdsp_arg;
typedef int (*cdsp_session_fn)(uint32_t, void *, uint32_t);
typedef int (*cdsp_open_fn)(const char *, uint64_t *);
typedef int (*cdsp_invoke_fn)(uint64_t, uint32_t, cdsp_arg *);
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

static lean_obj_res cdsp_miss(void) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string("libcdsprpc.so unavailable")));
}

static int cdsp_bind(void) {
    if (__atomic_load_n(&g_cdsp, __ATOMIC_ACQUIRE)) return 0;
    pthread_mutex_lock(&g_cdsp_mu);
    int ok = 0;
    if (!__atomic_load_n(&g_cdsp, __ATOMIC_RELAXED)) {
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
    int rc = g_session(2, &req, 8);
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

LEAN_EXPORT lean_obj_res linfer_cdsp_close(uint64_t h64) {
    if (cdsp_bind() != 0) return cdsp_miss();
    int rc = g_close(h64); if (rc) return cdsp_rc(rc);
    return lean_io_result_mk_ok(lean_box(0));
}

/* === O_DIRECT VA-Bank Table & Super-Tile GEMM === */
typedef struct {
    int in_use, closing, paged, is_rpcmem, fd;
    uint32_t gen, active_ops;
    uint8_t *ptr;
    uint64_t file_off, byte_len, file_size;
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
#ifdef O_DIRECT
    int fd = open(s, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) return linfer_err("bank open(O_DIRECT) failed", errno);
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
        if (cdsp_h64 != 0 && alen <= (1850ULL << 20) && cdsp_bind() == 0 && g_rpcmem_alloc && g_rpcmem_free) {
            ptr = (uint8_t *)g_rpcmem_alloc(25, 1u, (int)alen);
            if (!ptr) ptr = (uint8_t *)g_rpcmem_alloc(25, 0u, (int)alen);
            if (ptr) is_rpc = 1;
        }
        if (!ptr) {
            int rc = posix_memalign((void **)&ptr, LINFER_PAGE, (size_t)alen);
            if (rc != 0) { close(fd); return linfer_err("bank posix_memalign failed", rc); }
        }
        if (alen > byte_len) memset(ptr + byte_len, 0, (size_t)(alen - byte_len));
        int rrc = odirect_read_span(fd, file_off, fsz, ptr, byte_len);
        close(fd); fd = -1;
        if (rrc != 0) {
            if (is_rpc) g_rpcmem_free(ptr); else free(ptr);
            return linfer_err("bank O_DIRECT preload failed", rrc);
        }
    }
    pthread_mutex_lock(&g_bank_mu);
    for (uint32_t i = 0; i < LINFER_MAX_BANKS; i++) {
        if (!g_banks[i].in_use) {
            uint32_t g = g_banks[i].gen + 1u; if (g == 0u) g = 1u;
            g_banks[i] = (LinferBank){ 1, 0, paged ? 1 : 0, is_rpc, fd, g, 0u, ptr, file_off, byte_len, fsz };
            uint64_t hid = ((uint64_t)g << 16) | (i + 1u);
            pthread_mutex_unlock(&g_bank_mu);
            return lean_io_result_mk_ok(lean_box_uint64(hid));
        }
    }
    pthread_mutex_unlock(&g_bank_mu);
    if (fd >= 0) close(fd);
    if (ptr) { if (is_rpc) g_rpcmem_free(ptr); else free(ptr); }
    return linfer_err("bank table full", ENOMEM);
#else
    (void)file_off; (void)byte_len; (void)cdsp_h64; (void)paged;
    return linfer_err("O_DIRECT unsupported", ENOTSUP);
#endif
}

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
    uint8_t *ptr = b->ptr; int is_rpc = b->is_rpcmem, fd = b->fd;
    b->ptr = NULL; b->fd = -1; b->in_use = 0; b->closing = 0; b->gen++;
    pthread_mutex_unlock(&g_bank_mu);
    if (fd >= 0) close(fd);
    if (ptr) { if (is_rpc && g_rpcmem_free) g_rpcmem_free(ptr); else free(ptr); }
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

LEAN_EXPORT lean_obj_res linfer_bank_embed_row(uint64_t bank_id, uint64_t in_bank_off, uint32_t fmt_tag, uint32_t rows, uint32_t cols, uint32_t had_block, uint32_t row_idx) {
    if (!rows || rows > (1u << 24) || !cols || cols > 65536u || row_idx >= rows)
        return linfer_err("invalid embed_row args", EINVAL);
    if (fmt_tag == 5u || fmt_tag == 6u) {
        uint64_t eb = (fmt_tag == 5u) ? 2u : 4u, delta = (uint64_t)row_idx * cols * eb;
        if (delta > UINT64_MAX - in_bank_off) return linfer_err("embed_row offset overflow", EOVERFLOW);
        return linfer_bank_read_f32(bank_id, in_bank_off + delta, cols, fmt_tag);
    }
    if (fmt_tag > 3u) return linfer_err("unsupported embed fmt_tag", EINVAL);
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
    for (uint32_t cg = 0; cg < col_tiles; cg++) {
        const uint8_t *st = rt_ptr + (size_t)cg * total_st, *gp = st + lr * gb;
        uint16_t sb = (uint16_t)st[pb + lr * 2u] | ((uint16_t)st[pb + lr * 2u + 1u] << 8);
        float sc = host_fp16_to_f32(sb), *dst = row_pad + (cg << 6);
        if (cdsp_fmt == 1u) {
            for (uint32_t i = 0; i < 32u; i++) {
                dst[2u * i] = sc * ((float)(gp[i] & 0x0Fu) + offset);
                dst[2u * i + 1u] = sc * ((float)(gp[i] >> 4) + offset);
            }
        } else {
            for (uint32_t k = 0; k < 64u; k++) {
                uint32_t by = k >> 3, bi = k & 7u, u = 0u;
                for (uint32_t p = 0; p < bits; p++) u |= (((uint32_t)gp[8u * p + by] >> bi) & 1u) << p;
                dst[k] = sc * ((float)u + offset);
            }
        }
        if (had_block == 64u && fmt_tag <= 1u) host_fwht64(dst);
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

static void host_gemm_par(const void *vctx, uint32_t tid, uint32_t nth) {
    const HostGemmCtx *c = (const HostGemmCtx *)vctx;
    uint32_t per = (c->rows + nth - 1u) / nth;
    uint32_t r0 = tid * per, r1 = (r0 + per < c->rows) ? (r0 + per) : c->rows;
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
    uint32_t ct = c->col_tiles, tst = c->total_st, gb = c->gb, pb = c->pb, bits = c->bits;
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
                if (c->cdsp_fmt == 1u) {
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *xq = c->xq_all + idx * 64u;
                        int32_t dot = 0;
                        for (uint32_t i = 0; i < 32u; i++)
                            dot += (int32_t)(gp[i] & 0x0Fu) * xq[2u * i] + (int32_t)(gp[i] >> 4) * xq[2u * i + 1u];
                        acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                    }
                } else {
                    for (uint32_t m = 0; m < mb; m++) {
                        size_t idx = (size_t)(m0 + m) * ct + cg;
                        const int8_t *xq = c->xq_all + idx * 64u;
                        int32_t dot = 0;
                        for (uint32_t p = 0; p < bits; p++) {
                            int32_t part = 0;
                            for (uint32_t b = 0; b < 8u; b++) {
                                uint8_t byte = gp[8u * p + b];
                                const int8_t *xb = xq + 8u * b;
                                part += ((byte >> 0) & 1) * xb[0] + ((byte >> 1) & 1) * xb[1] +
                                        ((byte >> 2) & 1) * xb[2] + ((byte >> 3) & 1) * xb[3] +
                                        ((byte >> 4) & 1) * xb[4] + ((byte >> 5) & 1) * xb[5] +
                                        ((byte >> 6) & 1) * xb[6] + ((byte >> 7) & 1) * xb[7];
                            }
                            dot += (int32_t)((uint32_t)part << p);
                        }
                        acc[m] += sc * ((float)dot * c->xs_all[idx] + c->bias_all[idx]);
                    }
                }
            }
            for (uint32_t m = 0; m < mb; m++) c->y_out[(size_t)(m0 + m) * c->rows + r] = acc[m];
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_bank_gemm(uint64_t cdsp_h64, uint64_t src_bank_id, uint64_t in_bank_off, uint32_t fmt_tag, uint32_t m_tokens, uint32_t rows, uint32_t cols, uint32_t had_block, b_lean_obj_arg x_obj) {
    if (!lean_is_sarray(x_obj)) return linfer_err("x_f32 is not a ByteArray", EINVAL);
    if (!m_tokens || m_tokens > 4096u || !rows || rows > 300000u || !cols || cols > 65536u)
        return linfer_err("gemm shape rejected", EINVAL);
    if (fmt_tag > 6u || fmt_tag == 4u) return linfer_err("unsupported gemm fmt_tag", EINVAL);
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
    if (b->paged) {
        tmp_w = (uint8_t *)malloc((size_t)need_w);
        if (!tmp_w) { bank_release(b); return linfer_err("malloc weight failed", ENOMEM); }
        int rrc = odirect_read_span(b->fd, b->file_off + in_bank_off, b->file_size, tmp_w, need_w);
        if (rrc != 0) { free(tmp_w); bank_release(b); return linfer_err("paged weight pread failed", rrc); }
        w_ptr = tmp_w;
    } else w_ptr = b->ptr + in_bank_off;

    lean_object *y_ba = lean_alloc_sarray(1, (size_t)y_need, (size_t)y_need);
    float *y_out = (float *)lean_sarray_cptr(y_ba);
    const float *x_in = (const float *)lean_sarray_cptr(x_obj);

    if (cdsp_h64 != 0 && b->is_rpcmem && fmt_tag <= 3u && m_tokens <= 2u &&
        (uint64_t)rows * cols >= 4194304ULL && cdsp_bind() == 0) {
        float *x_pad = (float *)calloc(pad_cols, sizeof(float));
        float *y_strip = (float *)calloc(65536u, sizeof(float));
        if (!x_pad || !y_strip) {
            free(x_pad); free(y_strip); free(tmp_w); bank_release(b); lean_dec_ref(y_ba);
            return linfer_err("cdsp scratch alloc failed", ENOMEM);
        }
        for (uint32_t m = 0; m < m_tokens; m++) {
            memset(x_pad, 0, (size_t)pad_cols * 4u);
            memcpy(x_pad, x_in + (size_t)m * cols, (size_t)cols * 4u);
            for (uint32_t r0 = 0; r0 < pad_rows; r0 += 65536u) {
                uint32_t sr = (pad_rows - r0 < 65536u) ? (pad_rows - r0) : 65536u;
                uint64_t sw = (uint64_t)(sr >> 6) * ct * tst;
                uint32_t meta[4] = { cdsp_fmt, sr, pad_cols, (had_block == 64u && fmt_tag <= 1u) ? 64u : 0u };
                uint64_t ticks = 0;
                cdsp_arg pra[5]; memset(pra, 0, sizeof pra);
                pra[0].buf.pv = meta; pra[0].buf.nLen = sizeof meta;
                pra[1].buf.pv = (void *)(w_ptr + (uint64_t)(r0 >> 6) * ct * tst); pra[1].buf.nLen = (size_t)sw;
                pra[2].buf.pv = x_pad; pra[2].buf.nLen = (size_t)pad_cols * 4u;
                pra[3].buf.pv = y_strip; pra[3].buf.nLen = (size_t)sr * 4u;
                pra[4].buf.pv = &ticks; pra[4].buf.nLen = sizeof ticks;
                int rc = g_invoke(cdsp_h64, (1u << 24) | (3u << 16) | (2u << 8), pra);
                if (rc != 0) {
                    free(x_pad); free(y_strip); free(tmp_w); bank_release(b); lean_dec_ref(y_ba);
                    return cdsp_rc(rc);
                }
                uint32_t copy_r = (r0 + sr <= rows) ? sr : ((rows > r0) ? (rows - r0) : 0u);
                if (copy_r > 0u) memcpy(y_out + (size_t)m * rows + r0, y_strip, (size_t)copy_r * 4u);
            }
        }
        free(x_pad); free(y_strip); free(tmp_w);
        bank_release(b);
        return lean_io_result_mk_ok(y_ba);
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
        for (uint32_t m = 0; m < m_tokens; m++) {
            memset(x_work, 0, (size_t)pad_cols * 4u);
            memcpy(x_work, x_in + (size_t)m * cols, (size_t)cols * 4u);
            if (had_block == 64u && fmt_tag <= 1u)
                for (uint32_t cg = 0; cg < ct; cg++) host_fwht64(x_work + (cg << 6));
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
        free(x_work);
    }

    HostGemmCtx ctx = { fmt_tag, cdsp_fmt, bits, gb, pb, tst, m_tokens, rows, cols, ct,
                        w_ptr, x_in, xs_all, bias_all, xq_all, y_out };
    uint32_t want = ((uint64_t)rows * cols * m_tokens < 262144ULL) ? 1u : (rows / 4u);
    par_run(want, host_gemm_par, &ctx);
    free(xq_all); free(xs_all); free(bias_all); free(tmp_w);
    bank_release(b);
    return lean_io_result_mk_ok(y_ba);
}

/* === Parallel Gated DeltaNet, Block-4 QSA Online Softmax, and Logits Argmax/NLL === */
typedef struct {
    uint32_t m_tok, nk, nv, hd;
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
    float kv_mem[512], tok_v[512];
    for (uint32_t hv = h0; hv < h1; hv++) {
        uint32_t hk = hv / v_ratio; if (hk >= c->nk) hk = c->nk - 1u;
        float *rec = c->rec_out + (size_t)hv * hdd;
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
            float inv = 1.f / sqrtf(ss / (float)hd + c->eps);
            const float *zv = c->z_in + (size_t)m * val_dim + (size_t)hv * hd;
            float *od = c->core_out + (size_t)m * val_dim + (size_t)hv * hd;
            for (uint32_t j = 0; j < hd; j++)
                od[j] = (tok_v[j] * inv * c->norm_w[j]) * (1.f / (1.f + expf(-zv[j])));
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_deltanet_step(uint32_t m_tok, uint32_t nk, uint32_t nv, uint32_t hd, double eps, b_lean_obj_arg conv_obj, b_lean_obj_arg a_obj, b_lean_obj_arg b_obj, b_lean_obj_arg z_obj, b_lean_obj_arg alog_obj, b_lean_obj_arg dtb_obj, b_lean_obj_arg norm_obj, b_lean_obj_arg rec_obj) {
    if (!lean_is_sarray(conv_obj) || !lean_is_sarray(a_obj) || !lean_is_sarray(b_obj) || !lean_is_sarray(z_obj) ||
        !lean_is_sarray(alog_obj) || !lean_is_sarray(dtb_obj) || !lean_is_sarray(norm_obj) || !lean_is_sarray(rec_obj))
        return linfer_err("deltanet arg is not ByteArray", EINVAL);
    if (!m_tok || m_tok > 4096u || !nk || nk > 128u || nv < nk || nv > 256u || !hd || hd > 512u || !(eps > 0.0))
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
    size_t out_bytes = (size_t)((m_tok * vd + st) * 4ULL);
    lean_object *out_ba = lean_alloc_sarray(1, out_bytes, out_bytes);
    float *core_out = (float *)lean_sarray_cptr(out_ba), *rec_out = core_out + (size_t)(m_tok * vd);
    memcpy(rec_out, lean_sarray_cptr(rec_obj), (size_t)(st * 4ULL));
    DeltaNetCtx ctx = { m_tok, nk, nv, hd, feps, conv_in, qn_all, kn_all,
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
        if (c->mode == 0u) {
            uint32_t best_i = 0u; float best_v = row[0];
            for (uint32_t v = 1u; v < c->vocab; v++) {
                float x = row[v];
                if (x > best_v || (!(best_v == best_v) && (x == x))) { best_v = x; best_i = v; }
            }
            c->argmax_out[m] = best_i;
        } else {
            double mx = -1.0e300;
            for (uint32_t v = 0u; v < c->vocab; v++) if ((double)row[v] > mx) mx = (double)row[v];
            double lse = 0.0;
            for (uint32_t v = 0u; v < c->vocab; v++) lse += exp((double)row[v] - mx);
            if (!(lse > 0.0)) lse = 1.0e-300;
            uint32_t tgt = c->targets[m];
            double tl = (tgt < c->vocab) ? (double)row[tgt] : (mx - 50.0);
            c->nll_out[m] = (mx + log(lse)) - tl;
        }
    }
}

LEAN_EXPORT lean_obj_res linfer_logits_eval(uint32_t m_tok, uint32_t vocab, uint32_t mode, b_lean_obj_arg logits_obj, b_lean_obj_arg tgt_obj) {
    if (!lean_is_sarray(logits_obj) || !lean_is_sarray(tgt_obj))
        return linfer_err("logits_eval arg is not ByteArray", EINVAL);
    if (!m_tok || m_tok > 4096u || vocab < 2u || vocab > 1000000u || mode > 1u)
        return linfer_err("logits_eval shape rejected", EINVAL);
    if (lean_sarray_size(logits_obj) != (uint64_t)m_tok * vocab * 4ULL)
        return linfer_err("logits_eval byte size mismatch", EINVAL);
    if (mode == 1u && lean_sarray_size(tgt_obj) != (uint64_t)m_tok * 4ULL)
        return linfer_err("logits_eval targets byte size mismatch", EINVAL);
    if (mode == 0u) {
        lean_object *ba = lean_alloc_sarray(1, (size_t)m_tok * 4u, (size_t)m_tok * 4u);
        LogitsEvalCtx ctx = { m_tok, vocab, 0u, (const float *)lean_sarray_cptr(logits_obj),
                              NULL, (uint32_t *)lean_sarray_cptr(ba), NULL };
        par_run(m_tok, logits_eval_par, &ctx);
        return lean_io_result_mk_ok(ba);
    } else {
        double *nlls = (double *)calloc(m_tok, sizeof(double));
        if (!nlls) return linfer_err("logits_eval alloc failed", ENOMEM);
        LogitsEvalCtx ctx = { m_tok, vocab, 1u, (const float *)lean_sarray_cptr(logits_obj),
                              (const uint32_t *)lean_sarray_cptr(tgt_obj), NULL, nlls };
        par_run(m_tok, logits_eval_par, &ctx);
        double total = 0.0;
        for (uint32_t m = 0; m < m_tok; m++) total += nlls[m];
        free(nlls);
        lean_object *ba = lean_alloc_sarray(1, 8u, 8u);
        memcpy(lean_sarray_cptr(ba), &total, 8u);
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
