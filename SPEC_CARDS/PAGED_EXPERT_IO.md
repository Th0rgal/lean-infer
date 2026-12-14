# Paged expert reads

Repository `Th0rgal/lean-infer`, sync_commit `6322b8d375904cfda6bb068752ae709bed5d640f` (base before this change).
Covered files are `c/linfer_host_shim.c`, `tests/expert_read.c`, `tests/expert_read.sh` and `TRUSTED.md`.

## Promise and boundaries

For each active expert, `moe_routed_par` consumes the selected gate/up and down bytes in the same order as the resident path. A read or allocation error fails the MoE operation. No worker consumes a partially read expert. The caller must keep the file immutable throughout inference.

The bank lease and bounds checks in `linfer_moe_routed` and the FFI are unchanged. Only the worker's own scratch can receive these direct reads. On Linux and Android the model is opened with `O_DIRECT`. When the file position, scratch address and length are all multiples of 4096, `moe_read_expert` issues `pread` directly into scratch in chunks of at most 4 MiB. It retries interruptions and continues aligned short reads. An unaligned suffix or request uses `odirect_read_span` on the same descriptor. Apple retains the existing `F_NOCACHE` path. A filesystem may have additional alignment requirements or reject direct I/O. System call errors propagate to the caller.

## Evidence

* **Formal scope.** `LeanInfer.Proofs.expertRead_progress` in `DirectIoProofs.lean` proves that every successful chunk reduces the remaining length, preserves the exact end and stays within the file. An aligned suffix implies aligned source and destination cursors given aligned starting values. `AxiomAudit.lean` checks the proof dependencies.

* **Executable positive case.** Run `bash tests/expert_read.sh` on Linux with Lean headers and a filesystem supporting direct I/O. A worker processes two HQ3 experts with 2,048 hidden and 512 intermediate channels. The test compares every output byte with resident execution, checks four reads and two aligned allocations, and verifies direct read destinations.
* **Failure and fallback cases.** The fixture exercises interrupted, short and failed reads, a truncated file, file and bank bounds, a request larger than 4 MiB, and separately misaligned addresses, offsets and sizes. It checks the unaligned slices and adjacent sentinel bytes.
* **Measurement.** Add `--bench` to alternate between the existing bounce reader and direct scratch for four expert pairs per round. Each mode allocates two destinations, reads 5,111,808 bytes and checks the final pair outside the timed interval. The reported aligned allocation count excludes ordinary `malloc` calls. This benchmark excludes compute and does not measure storage bytes saved. A successful aligned read avoids the intermediate buffer and copy while reading the same weights.
* **Unchecked.** These native operations remain within the C trust boundary. No Lean theorem covers system call behavior, memory alignment or native arithmetic. Hardware throughput, actual file cache residency and memory pressure require separate measurements.
