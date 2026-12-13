# CDSP bank transport

## Observable contract

A loaded RPC bank has one live allocation until all acquired operations drain. The host serializes commands. A submitted strip succeeds only when FastRPC returns success, the completion sequence matches the submitted sequence and the DSP status is zero. A failed command produces an IO error. Closing an active helper session with mapped banks is rejected.

The first 64 bytes of the control page contain `DoorbellState`. Weights begin at byte 4096. Input and output scratch each hold up to 65,536 floats beyond the aligned weight extent. Offsets in the command are relative to the weight base. The 1850 MiB allocation cap includes scratch. A preposted command returns after one completion. An initially idle slot keeps the polling protocol.

## Scope and evidence

[Doorbell](../LeanInfer/Contracts/Doorbell.lean) describes the pure command lifecycle. The kernel does not prove the C wire format, FastRPC ABI, OS descriptor ownership, DMA coherence or progress. The glibc transport requires the glibc 2.34 spawn close-from action and supports the probe and bank path. Standalone Method 1 byte-array calls require native FastRPC.

Run `bash tests/bridge.sh` on glibc Linux. The test substitutes a memfd provider and a test launcher. It checks the probe, invalid allocation, two shared-weight updates, an invalid format, busy close and reopening. The Android linker, vendor driver, HVX timing and cache behavior require physical-device receipts.

The host samples available RAM and cgroup headroom before preloading each bank, including pinned banks. It pages a bank when the expected remainder would fall below 2560 MiB plus 8 MiB for staging. Concurrent allocations can still reduce available memory. Monitor the device throughout a run.
