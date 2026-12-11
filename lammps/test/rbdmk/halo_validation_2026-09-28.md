# Halo communication optimization validation — 2026-09-28

Scope: `RbdmkHaloExchange`, including calls through `RbdmkAutoExchange`.

## Changes

- Enumerate one canonical cyclic shift per distinct non-self peer. For an axis
  with P ranks and reach k, the count handshake uses min(2k, P-1) sends per rank.
  Wrapped offsets no longer create redundant zero-payload handshakes.
- Replace the fixed 15-hop limit and fixed request arrays with a plan bounded
  by the number of peers. Requested remote contributions are no longer dropped
  when the required reach exceeds that limit.
- Reuse plan, count and MPI request storage across calls. Send lengths come
  from current box counts, including when mode counts or occupancy shrink.
- Count distinct peers directly, avoiding a temporary vector and sort.

The axis order, canonical accumulation order for previously supported routes,
and staging of received values until all sends complete are preserved.

## Executed checks

Tests ran in existing Slurm job 7125889 on one Genoa node with OpenMPI 4.1.8.
Compilation used one task; MPI runs used at most 32 tasks. The validation
command completed successfully within its 300-second timeout. Additional full
32-rank geometry checks each completed within a 40-second timeout. Build products,
compiler temporary files and logs were directed to `test/rbdmk/build-halo/`.

| Test | Coverage | Result |
|---|---|---|
| `test_halo_plan` | Axes of 1–65 ranks; reach 0 through twice the axis size and INT_MAX | PASS |
| `test_halo_reuse`, FP32 and FP64 | 1, 2, 3, 4, 32 ranks; three axes; reversed rank map; shrinking batches; empty fields | PASS |
| `test_halo`, FP32 | 2, 3, 4, 32 ranks; 396 configurations | PASS; maximum relative exchange error 9.81e-8 |
| `test_halo`, FP64 | 2, 3, 4, 32 ranks; 396 configurations | PASS; maximum relative exchange error 1.57e-15 |
| Previous `rbdmk_comm.cpp` from HEAD, same reuse regression | 32 ranks | Expected FAIL; 294 coefficient comparisons failed |
| Edited shell scripts and tracked diff | `bash -n`, `git diff --check` | PASS |

The full halo tests cover nonuniform cuts, clustered ownership, periodic
boundary crossings, multiple tree levels and smaller batches following full
batches. The previous-code negative control also fails the handshake and empty
batch assertions: 972 assertions fail in total, with a normal test failure exit
code rather than a timeout.

The 32-rank full oracle covers every process-grid factorization, including
32×1×1 domains with geometrically required reach beyond 15 hops. All 792 full
configurations across both precisions passed after the packing revert.

The executed command sequence is retained in
`build-halo/validate.sh`; logs follow `halo.<wire>.n<ranks>.log`,
`reuse.<wire>.n<ranks>.log`, and `before.n32.log` in the same directory.
That directory is ignored by Git. Portable test build instructions are in
`README.md`.

## Performance interpretation

The initial version also skipped repeated initialization of the outgoing wire
buffers. Subsequent icpx measurements found a regression from that change and
it was reverted; see `halo_performance_2026-09-28.md` for the final comparison.

The retained changes remove redundant messages and peer sorting by
construction. These checks establish routing and numerical correctness;
the separate `halo_performance_2026-09-28.md` records communication and complete
LAMMPS-loop timings, including their limited performance benefit.
