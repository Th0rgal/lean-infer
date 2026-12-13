/* AArch64 Bionic FastRPC owner. Only fd 3 carries the private control protocol.
   Use the Android dynamic linker and system libc/libdl, without NDK headers. */
#include "linfer_bridge.h"
#ifdef __ANDROID__
extern void *dlopen(const char *, int);
extern void *dlsym(void *, const char *);
extern long recv(int, void *, size_t, int);
struct iovec { void *iov_base; size_t iov_len; };
struct msghdr {
    void *msg_name; unsigned msg_namelen;
    struct iovec *msg_iov; size_t msg_iovlen;
    void *msg_control; size_t msg_controllen; int msg_flags;
};
struct cmsghdr { size_t cmsg_len; int cmsg_level, cmsg_type; };
extern long sendmsg(int, const struct msghdr *, int);
#define RTLD_NOW 2
#define SOL_SOCKET 1
#define SCM_RIGHTS 1
#define MSG_NOSIGNAL 0x4000
#define MSG_TRUNC 0x20
extern void __libc_init(void *, void *, int (*)(int, char **, char **), void *);
__asm__(".global _start\n_start:\nmov x0, sp\nb bionic_start\n");
#else
#include <dlfcn.h>
#include <sys/socket.h>
#endif

static uint8_t *banks[BR_SLOTS];
static uint32_t sizes[BR_SLOTS];

static int reply(BridgeMsg *msg, int fd) {
    struct iovec io = {msg, sizeof(*msg)};
    struct msghdr hdr = {.msg_iov = &io, .msg_iovlen = 1};
    struct { struct cmsghdr c; int fd; unsigned pad; } rights = {
        {sizeof(struct cmsghdr) + sizeof(int), SOL_SOCKET, SCM_RIGHTS}, fd, 0
    };
    if (fd >= 0) {
        hdr.msg_control = &rights;
        hdr.msg_controllen = sizeof(rights);
    }
    return sendmsg(3, &hdr, MSG_NOSIGNAL) == sizeof(*msg);
}

int main(int argc, char **argv, char **envp) {
    (void)argc; (void)argv; (void)envp;
    void *so = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!so) return 2;
    int (*session)(uint32_t, void *, uint32_t) = dlsym(so, "remote_session_control");
    int (*open64)(const char *, uint64_t *) = dlsym(so, "remote_handle64_open");
    int (*close64)(uint64_t) = dlsym(so, "remote_handle64_close");
    cdsp_invoke_fn invoke = dlsym(so, "remote_handle64_invoke");
    void (*init)(void) = dlsym(so, "rpcmem_init");
    void *(*alloc)(int, uint32_t, int) = dlsym(so, "rpcmem_alloc");
    void (*release)(void *) = dlsym(so, "rpcmem_free");
    int (*to_fd)(void *) = dlsym(so, "rpcmem_to_fd");
    if (!session || !open64 || !close64 || !invoke || !alloc || !release || !to_fd) return 3;
    if (init) init();
    uint64_t h = 0;
    BridgeMsg m;
    while (recv(3, &m, sizeof(m), MSG_TRUNC) == sizeof(m)) {
        int fd = -1;
        unsigned i = m.slot;
        m.rc = -1;
        if (m.op == BR_OPEN && !h && m.uri[0] && !m.uri[sizeof(m.uri)-1]) {
            int req[] = {3, 1};
            m.rc = session(2, req, sizeof(req));
            if (!m.rc) m.rc = open64(m.uri, &h);
            m.handle = h;
        } else if (h && m.handle == h && i < BR_SLOTS) {
            switch (m.op) {
            case BR_PROBE: {
                cdsp_arg a = {.buf = {m.probe, sizeof(m.probe)}};
                m.rc = invoke(h, 0x100u, &a);
                break;
            }
            case BR_ALLOC:
                if (banks[i] || m.bytes <= BR_EXTRA || m.bytes > BR_LIMIT ||
                    (m.bytes & 4095u)) break;
                banks[i] = alloc(25, 1, (int)m.bytes);
                if (!banks[i]) break;
                fd = to_fd(banks[i]);
                if (fd < 0) { release(banks[i]); banks[i] = NULL; break; }
                sizes[i] = m.bytes;
                m.rc = 0;
                break;
            case BR_FREE:
                if (!banks[i]) break;
                release(banks[i]);
                banks[i] = NULL;
                m.rc = 0;
                break;
            case BR_STEP:
                if (banks[i]) m.rc = bridge_step(invoke, h, banks[i], sizes[i]);
                break;
            case BR_CLOSE:
                m.rc = close64(h);
                if (!m.rc) h = 0;
                break;
            }
        }
        if (!reply(&m, fd) || m.op == BR_CLOSE) break;
    }
    if (h) close64(h);
    for (unsigned i = 0; i < BR_SLOTS; ++i) if (banks[i]) release(banks[i]);
    return 0;
}

#ifdef __ANDROID__
void bionic_start(void *raw) {
    static void *ctors[4];
    __libc_init(raw, NULL, main, ctors);
    __builtin_unreachable();
}
#endif
