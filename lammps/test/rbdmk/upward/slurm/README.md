# Multi-node Slurm jobs for the upward-pass demo

Targets **genoa** nodes (96 cores, 1.5 TB, `ib-genoa`), **2 to 8 nodes**
(192 to 768 ranks). Each job allocates 8 nodes once and runs every rank count
inside that allocation with `srun -N <nodes> -n <tasks>`, so the whole sweep
sees identical hardware and the queue is hit once instead of five times.

## Submitting

These are not submitted automatically — allocating cluster resources is a
manual check-in point. Run them yourself:

```bash
cd test/rbdmk/upward/slurm
sbatch gates.sbatch        # upward correctness, ~1 h wall,  8 nodes
sbatch campaign.sbatch     # upward scaling + fan-in, ~3 h,  8 nodes
sbatch plan11.sbatch       # the section 11 grid, ~4 h, 8 nodes
sbatch downward.sbatch     # full pipeline, ~3 h, 8 nodes
sbatch recheck768.sbatch   # re-measure the anomalous 768-rank point, ~1 h
```

Fewer nodes: `sbatch --nodes=4 campaign.sbatch` — `NODE_LIST` trims itself to
what the allocation holds. Different partition: `sbatch --partition=gen ...`
(the scripts default to `ccm`).

Cluster docs: <https://wiki.flatironinstitute.org/SCC/Software/Slurm>

## Preflight

Every job runs a cross-node MPI smoke test before it starts measuring
anything, and exits non-zero if it fails. It catches the two things that
otherwise waste a whole allocation one launch at a time:

1. **Binaries not visible on every node.** The batch script runs on the first
   node of the allocation only. Building into node-local `/tmp` gives
   `slurmstepd: error: execve(): ...: No such file or directory` on every
   other node — this cost jobs 6778626–8. `BIN` defaults to
   `$HOME/.cache/upward-bin/$SLURM_JOB_ID`, which is GPFS and therefore shared;
   it is removed on exit.
2. **A launcher that cannot start a multi-node job.** If `srun --mpi=pmix`
   misbehaves, resubmit with `LAUNCHER=mpirun sbatch <job>.sbatch`. The scripts
   pick `srun` when Slurm reports pmix support and fall back to `mpirun`
   otherwise.

## What each job answers

| job | question |
|---|---|
| `gates.sbatch` | Does anything in the schedule derivation depend on ranks sharing memory? Runs the M2–M6 suite at 192–768 ranks, plus the section 11 grids that need exact rank counts (60 = 5x4x3, 120 = 4x5x6, 125 = 5x5x5). |
| `campaign.sbatch` | Four sweeps: **A** fan-in validation off-node, **B** the communication-dominated regime, **C** strong scaling, **D** weak scaling. |
| `plan11.sbatch` | The section 11 benchmark grid as written: base 3³, levels 3–6, modes 32–2048, processor grids 2x2x2 / 3x3x3 / 4x4x4 / 4x5x6, and the misaligned leaf 48³ against 5x4x3. |
| `recheck768.sbatch` | Job 6780407's 768-rank strong-scaling point was slower than 576 in absolute terms with a higher `upward` time despite less work per rank -- not physical. Interleaves 384/576/768 over five passes and separates rank count from grid factorisation. |
| `downward.sbatch` | The full pipeline off-node: correctness, the bounded-vs-growing fan-out claim, **p2p against `MPI_Ineighbor_alltoallv`**, strong and weak scaling, a lateral-dominated mode sweep, and the overlap probe. |

## What `downward.sbatch` is chasing

The on-node results
(`docs/superpowers/reports/2026-08-07-downwardpass-demo.md`) decide what is
worth an allocation:

- **The downward pass is not the problem.** Downward accumulation plus leaf
  redistribution are ~2% of runtime at 96 ranks and stay flat under strong
  scaling. Do not expect this job to find anything there.
- **The lateral O2I is.** Strong-scaling efficiency fell 98.4% → 72.7% between
  64 and 96 ranks and essentially all of it was `lat wait` (0.0039 → 0.0145 s).
  At M=512 the lateral exchange moved 361 MiB against the downward back-end's
  0.49 MiB — a factor of 700. Sweeps C, F and G target it.
- **Two questions one node cannot answer.** Whether that 96-rank turnover is a
  shared-memory artefact or a real communication limit; and whether
  `MPI_Ineighbor_alltoallv` beats explicit Isend/Irecv once the 26 peers are
  genuinely across a fabric rather than in shared memory, where the on-node
  comparison was close to meaningless.

Memory: the heaviest configuration (levels 6, M=512) needs ~3.7 GB/rank at 8
ranks and about 155 MB/rank at 192, well inside the 12 GB ceiling, so no
configuration should print SKIP.

## The one that matters most: campaign sweep B

Everything measured on a single node so far has communication at **under 5% of
total time**, which means none of the existing timing tables are evidence for
or against the plan's section 13 claim — they measure per-particle scatter
cost, where the tree happens to also win by 24–25%. See §8 of
`docs/superpowers/reports/2026-08-07-upwardpass-scaling.md`.

Sweep B is built to close that gap. It uses a single-root octree so the level-0
owner receives from every other rank, and deliberately small per-rank particle
counts (1500) and mode counts (32) so the `ranks−1` message latencies are no
longer hidden behind the `N·M` sincos pass. At 768 ranks the flat root owner
posts 767 receives against the tree's 7.

**Read sweep B as an isolation experiment, not a workload.** 1500
particles/rank is far below anything physical. It answers "does high fan-in
cost wall time on a real fabric", which is a different question from "is the
tree faster on a realistic problem".

## Reading the output

Each `bench_upward` invocation prints, per level: tree and flat max fan-in,
message counts, active owner count; then totals with bytes and max endpoint
load; then `T = max_r T_r` broken into `p2n / local / pack / wait / unpack`.

Two things to check first:

- **`MISMATCH` lines.** The bench computes the fan-in analytically and compares
  it against what actually went over the wire. Silence is the pass. Any
  MISMATCH means the ownership model and the real schedule have diverged, and
  every other number in that run is suspect.
- **`wait` as a fraction of `total`.** If it is still a few percent, the run is
  compute-bound and its timings say nothing about communication regardless of
  how the fan-in numbers look.

CSVs are appended to `docs/superpowers/reports/data/upward_<jobname>.<jobid>.csv`,
keyed by job id so concurrent jobs never collide.

## Expected results, to be checked against

From one node (96 ranks max), for the single-root octree:

- flat max fan-in = `ranks − 1` exactly; tree max fan-in = 7, at every rank
  count from 8 to 96
- strong scaling 93–104% efficient to 96 ranks
- weak scaling: tree +2.3%, flat +11.9% from 1 to 64 ranks
- time linear in mode count for both paths

The multi-node runs extend the first of these past 96 and test whether the
others survive leaving the socket.
