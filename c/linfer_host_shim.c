/*
 * linfer_host_shim.c — Host-side O_DIRECT page reader for lean-infer Engram shards.
 * Bound 1-to-1 by `LeanInfer/Host/OdirectFfi.lean`; line-count + FNV-1a-64 locked in `TRUSTED.md`.
 * Every read and write is page-aligned (offset and length multiples of 4096). Reads are bounded by
 * LINFER_MAX_READ, staged through a 4096-aligned bounce buffer (O_DIRECT user-buffer rule) and must
 * be complete: short reads (EOF) and misaligned requests fail closed with an IO error, never
 * partial data. Writes use pwrite on an O_RDWR | O_DIRECT descriptor (no FILE* seek/read/write).
 * Signatures follow the Lean v4.36 `IO` FFI convention: no world argument, scalars unboxed.
 */
#ifndef __APPLE__
#define _GNU_SOURCE
#endif
#define _FILE_OFFSET_BITS 64
#include <lean/lean.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define LINFER_PAGE 4096u
#define LINFER_MAX_READ (1u << 20)

static lean_obj_res linfer_err(const char *what, int e) {
    char msg[128];
    snprintf(msg, sizeof msg, "linfer_host_shim: %s (errno %d)", what, e);
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

/* Open `path` read-only with O_DIRECT (no page-cache fill). Fails closed where O_DIRECT is absent. */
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

/* Size in bytes of the open file `fd` (fstat). */
LEAN_EXPORT lean_obj_res linfer_odirect_size(uint32_t fd) {
    struct stat st;
    if (fstat((int)fd, &st) != 0) return linfer_err("fstat failed", errno);
    if (st.st_size < 0) return linfer_err("negative file size", EINVAL);
    return lean_io_result_mk_ok(lean_box_uint64((uint64_t)st.st_size));
}

/* Read exactly `len` bytes at `off` into a fresh ByteArray. Requires off % 4096 == 0,
 * len % 4096 == 0 and 0 < len <= LINFER_MAX_READ; any short read is an error. */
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

/* Open `path` read-write with O_DIRECT, creating it mode 0600 if absent (no page-cache fill). */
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

/* Write exactly `len` bytes of `data` at `off` with pwrite. Requires off % 4096 == 0,
 * len % 4096 == 0 and len > 0. Copies into a 4096-aligned bounce buffer first. */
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

/* Close `fd`. */
LEAN_EXPORT lean_obj_res linfer_odirect_close(uint32_t fd) {
    if (close((int)fd) != 0) return linfer_err("close failed", errno);
    return lean_io_result_mk_ok(lean_box(0));
}
