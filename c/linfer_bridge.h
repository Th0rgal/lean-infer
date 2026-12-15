#ifndef LINFER_BRIDGE_H
#define LINFER_BRIDGE_H
#include <stdint.h>
#include <stddef.h>

/* Private AF_UNIX SOCK_SEQPACKET protocol. Both peers are little-endian LP64. */
enum { BR_OPEN = 1, BR_PROBE, BR_ALLOC, BR_FREE, BR_STEP, BR_CLOSE };
enum { BR_SLOTS = 32, BR_CTRL = 4096, BR_VECTOR = 65536 * 4,
       BR_EXTRA = BR_CTRL + 2 * BR_VECTOR, BR_LIMIT = 1920 * 1024 * 1024 + BR_EXTRA };
typedef struct {
    uint32_t op, slot, bytes;
    int32_t rc;
    uint64_t handle;
    uint32_t probe[8];
    char uri[512];
} BridgeMsg;

typedef struct {
    uint32_t magic, cmd, seq, done_seq, fmt, rows, cols, had_block;
    uint32_t w_off, x_off, y_off, rc;
    uint64_t ticks;
    uint32_t pad[2];
} DoorbellState;
typedef struct {
    uint32_t gu_off, dn_off;
    uint16_t x_row, y_row, mb, pad;
} MoePairDesc;
_Static_assert(sizeof(DoorbellState) == 64, "doorbell ABI");
_Static_assert(sizeof(MoePairDesc) == 16, "moe pair ABI");
_Static_assert(sizeof(BridgeMsg) == 568, "bridge ABI");

typedef struct { void *pv; size_t nLen; } cdsp_buf;
typedef union { cdsp_buf buf; uint32_t h; uint64_t h64; } cdsp_arg;
typedef int (*cdsp_invoke_fn)(uint64_t, uint32_t, cdsp_arg *);

/* Return the changed control slot and output strip as explicit FastRPC outputs.
   Weight storage is never serialized into a control message. */
static inline int bridge_step(cdsp_invoke_fn invoke, uint64_t handle,
                              uint8_t *base, uint32_t bytes) {
    cdsp_arg args[4];
    args[0].buf = (cdsp_buf){base, sizeof(DoorbellState)};
    args[1].buf = (cdsp_buf){base + BR_CTRL, bytes - BR_CTRL};
    args[2].buf = args[0].buf;
    args[3].buf = (cdsp_buf){base + bytes - BR_VECTOR, BR_VECTOR};
    return invoke(handle, 0x02020200u, args);
}
#endif
