#!/usr/bin/env bash
# run_gridtest.sh -- gates for `kspace_style rbdmk ... near exact` (hybrid DMK Phase 1, Task 4).
#
#   ./run_gridtest.sh [A] [B] [C]      (default: all three)
#
# Environment:
#   LMP=<lmp>      binary under test (default ../../build-grid/lmp). Single rank, except Gate C
#                  case 7, which runs `$MPIRUN -np 2` (MPIRUN default mpirun: the binary's own MPI;
#                  RBDMK_KDUMP is passed through the environment, as OpenMPI does for local ranks).
#   DECK=<deck>    in.gridtest (default ../../../rbdmk_benchmark/bench/in.gridtest)
#   CONFIGS=<dir>  frozen water configs (default /mnt/ceph/users/xgao1/rbdmk/configs)
#   OUT=<dir>      scratch for logs and RBDMK_KDUMP dumps (default ${TMPDIR:-/tmp}/rbdmk_gridtest.$USER)
#   FMAX/FRMS      Gate A bounds (default 8e-5 / 2e-5: the production FP32 grid; Task 5's oracle
#                  build, -DRBDMK_GRID_FP64_ORACLE -DRBDMK_HEAD_FP64_ORACLE, uses FMAX=1e-5)
#
# GATE A -- `near exact` against the deterministic FULL-SET head, PER-ATOM k-space forces.
#   L=80 cfg1, r_c 20, n_per_leaf 200 -> depth 1 (one near level). `head 9` at eps 1e-3 is the
#   whole near mode set (radius 9), so `head 9 p 0 near sampled` is the existing exact-by-head
#   path (eval_level_fast, FP32 head) and `near exact p 0` the new grid channel; both are dumped
#   with RBDMK_KDUMP and compared per atom by kdump_compare.py.
#   THE FAR FIELD CANCELS: in.gridtest fixes the timestep and the far batch is seeded by it, so
#   both arms draw the SAME far batch and accumulate the same far forces first; dF is the near
#   channels' difference alone. Asserted, not assumed: the comparison is repeated at pF 1 and
#   pF 200 and the two dF fields must agree (kdump_compare.py --ddiff, bound 1e-9 absolute
#   kcal/mol/A against a dF of ~1e-5). Repeated once with the box origin moved to the centre
#   (in.gridtest -v shift 1): the module only ever sees xw = (x - boxlo) wrapped into [0,prd).
#   The bound is applied to the NEAR-ONLY normalisation (test_grid's convention; the stricter):
#   NEARRMS_L80 is the rms near-level k-space force of L=80 cfg1 at eps 1e-3 / depth 1, measured
#   with eval_level_fast over the full set x qqrd2e; the program and its exact build/run lines
#   are committed as nearrms_ref.cpp (re-derive it there whenever the config, eps or near mode
#   set changes). The total-k-space normalisation is printed alongside.
#
# GATE B -- the SAMPLED estimator is unbiased against the EXACT level, on per-atom MEAN forces.
#   L=40 cfg1, r_c 10. n_per_leaf 25, NOT 200: at 200 the depth formula gives L=0 (6417 atoms /
#   (64*200) < 1), a tree with no near levels, on which this gate would be vacuous; 25 gives
#   depth 1 (h_leaf 5.0). 120 reps of `head 6 pN 120 near sampled` and 120 reps of `near exact`
#   at the same timesteps; kdump_meanz.py z-tests the PAIRED per-step difference (see its header
#   for why paired) and passes iff frac(|z|>3) <= 0.5 % and |mean z| <= 0.05.
#
# GATE C -- the `near exact` refusals, committed (final review Important 3; ruling Final-3).
#   L=40 cfg1, r_c 10, n_per_leaf 25 (depth 1), small inline decks written to $OUT. Each REFUSAL
#   case must exit non-zero AND print its named ERROR (a run that exits 0, or fails with any other
#   message, is a gate FAILURE):
#     1  `near exact head 6`                      2a/2b `p -1` (near exact / near sampled)
#     3  `near sampled`, p 0, no head
#     5  `near exact` + fix npt iso               6  `near exact` + fix deform
#   and four CONTROLS must exit 0 with no ERROR:
#     4  `near exact exchange tree`, 1 rank. Was a refusal (ruling C1) until the MPI box-owner
#        grid transport (lammps-rbdmk PR #2): `near exact` now never builds the sampled tree
#        backend, so the exchange keyword is inert. Must print the EXACT banner and produce
#        KDUMP forces BYTE-IDENTICAL to case 7's np 1 run (same transport, same procgrid).
#     7  `near exact` under `mpirun -np 2`. Was a refusal ("single-rank in this version") until
#        PR #2. Must run, and its per-atom NEAR force must agree with np 1 at the FP32
#        decomposition class of spec 2026-10-08-hybrid-dmk-design rev 4 §4: rms <= 1e-6 of the
#        near-only force rms (NEARRMS_L40). The dump holds TOTAL k-space force, and the far
#        field's np 1 -> np 2 change (FP64 Sf at one rank, FP32 Allreduce of partials at two) is
#        several times that bound on its own, so the far field is cancelled the way Gate A
#        cancels it: the same deck is run with Gate A's reference channel (`head 9 p 0 near
#        sampled`, exact by head) at np 1 and 2, whose far batch and far forces are identical,
#        and the gate reads rms_i |dF_exact,i - dF_ref,i| with dF = F(np 2) - F(np 1)
#        (kdump_compare.py --ddiff, DDIFF_RMS). That residual is the exact channel's np change
#        minus the head channel's, so it bounds the pair; the uncancelled total-force
#        agreement of both channels is printed alongside.
#     8  `near sampled exchange tree`, 1 rank, run 0 (the C1 dispatch leaves the sampled tree alone)
#     9  `near exact p 0` (no head; ruling M16): run 0, change_box all x/y/z scale 1.01 remap, run 0.
#        The second setup() REBUILDS the grids (the near-field banner is printed twice, n_g/boxes
#        shown) and the second elong differs from the first. The residual pair cutoff must equal
#        h_leaf = r_c/2^L, and r_c follows a non-commensurate box only through that cutoff
#        (RBDMK::init case (c)), so the deck re-issues pair_style at 1.01 x 5.0 = 5.05 after the
#        change_box -- without it init() refuses the 40.4 A box as incommensurate with r_c 10.
set -u
cd "$(dirname "$0")"
HERE=$PWD
REPO=$(cd ../.. && pwd)
LMP="${LMP:-$REPO/build-grid/lmp}"
DECK="${DECK:-$REPO/../rbdmk_benchmark/bench/in.gridtest}"
CONFIGS="${CONFIGS:-/mnt/ceph/users/xgao1/rbdmk/configs}"
OUT="${OUT:-${TMPDIR:-/tmp}/rbdmk_gridtest.$USER}"
FMAX="${FMAX:-8e-5}"
FRMS="${FRMS:-2e-5}"
# Near-only rms |F| (kcal/mol/A), from nearrms_ref.cpp (L80 cfg1, nroot 4, npl 200 -> 6.120845e-01).
# IN ABSOLUTE UNITS the Gate A bounds are therefore, on max_i|dF_i| and rms_i|dF_i|:
#   production FMAX 8e-5 -> 4.897e-5 kcal/mol/A,  FRMS 2e-5 -> 1.224e-5 kcal/mol/A
#   FP64 oracle FMAX 1e-5 -> 6.12e-6 kcal/mol/A
NEARRMS_L80=0.6120845
# Same program, L40 cfg1, nroot 4, npl 25 (Gate B/C's config): 1.923030e+00 (nearrms_ref.cpp header).
NEARRMS_L40=1.923030
NREPB="${NREPB:-120}"
GATES=("$@")
[ ${#GATES[@]} -eq 0 ] && GATES=(A B C)
MPIRUN="${MPIRUN:-mpirun}"

for f in "$LMP" "$DECK" "$CONFIGS/L80/spce_L80.cfg1.data" "$CONFIGS/L40/spce_L40.cfg1.data"; do
  [ -e "$f" ] || { echo "FATAL: missing $f"; exit 2; }
done
mkdir -p "$OUT"
echo "# run_gridtest.sh $(date -Is) host=$(hostname -s) LMP=$LMP DECK=$DECK OUT=$OUT"
NFAIL=0
fail() { echo "FAIL: $*"; NFAIL=$((NFAIL + 1)); }

# lmp <name> <deck vars...>: one run with RBDMK_KDUMP=$OUT/<name>; aborts the gate on a LAMMPS error
lmp() {
  local name=$1; shift
  rm -f "$OUT/$name".r*.s* "$OUT/$name.log"
  RBDMK_KDUMP="$OUT/$name" "$LMP" -in "$DECK" -log "$OUT/$name.log" -screen none "$@" \
    > "$OUT/$name.stdout" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || grep -q "^ERROR" "$OUT/$name.log"; then
    fail "$name: lmp exited $rc"; grep -h "ERROR" "$OUT/$name.log" "$OUT/$name.stdout" | head -3
    return 1
  fi
  return 0
}

gate_a() {
  local D80="$CONFIGS/L80/spce_L80.cfg1.data" common pf sh tag
  common=(-v dfile "$D80" -v rc 20 -v npl 200 -v hleaf 10.0 -v nrep 1)
  for pf in 20 1 200; do
    for sh in 0 1; do
      [ "$sh" = 1 ] && [ "$pf" != 20 ] && continue
      tag="pf${pf}_sh${sh}"
      echo "=== Gate A: pF=$pf shift=$sh ==="
      lmp "A_ref_$tag" "${common[@]}" -v pF "$pf" -v shift "$sh" -v nearmode sampled -v headn 9 -v pN 0 || continue
      lmp "A_exact_$tag" "${common[@]}" -v pF "$pf" -v shift "$sh" -v nearmode exact -v headn -1 -v pN 0 || continue
      grep -h "RBDMK head:\|RBDMK near field:" "$OUT/A_ref_$tag.log" "$OUT/A_exact_$tag.log" | sort -u
      python3 "$HERE/kdump_compare.py" "$OUT/A_ref_$tag.r0.s1" "$OUT/A_exact_$tag.r0.s1" \
        --fmax "$FMAX" --frms "$FRMS" --fnorm "$NEARRMS_L80" || fail "Gate A $tag bounds"
    done
  done
  echo "=== Gate A: far-field cancellation (dF at pF 1 vs pF 200) ==="
  local dd
  dd=$(python3 "$HERE/kdump_compare.py" --ddiff "$OUT/A_ref_pf1_sh0.r0.s1" "$OUT/A_exact_pf1_sh0.r0.s1" \
         "$OUT/A_ref_pf200_sh0.r0.s1" "$OUT/A_exact_pf200_sh0.r0.s1") || fail "Gate A ddiff"
  echo "$dd"
  python3 -c "import sys; v=float(sys.argv[1]); sys.exit(0 if v <= 1e-9 else 1)" \
    "$(echo "$dd" | sed -n 's/.*= \([0-9.e+-]*\) (abs).*/\1/p')" || fail "Gate A: dF depends on pF (far did not cancel)"
}

gate_b() {
  local D40="$CONFIGS/L40/spce_L40.cfg1.data" common
  common=(-v dfile "$D40" -v rc 10 -v npl 25 -v hleaf 5.0 -v nrep "$NREPB" -v pF 20)
  echo "=== Gate B: L=40 cfg1, $NREPB reps, head 6 pN 120 sampled vs exact (paired) ==="
  lmp B_sampled "${common[@]}" -v nearmode sampled -v headn 6 -v pN 120 || return
  lmp B_exact "${common[@]}" -v nearmode exact -v headn -1 -v pN 0 || return
  grep -h "RBDMK topology\|RBDMK head:\|RBDMK near field:" "$OUT/B_sampled.log" "$OUT/B_exact.log" | sort -u
  grep -q "L=1 " "$OUT/B_exact.log" || fail "Gate B: config is not depth 1 (vacuous gate)"
  python3 "$HERE/kdump_meanz.py" "$OUT/B_sampled" "$OUT/B_exact" "$NREPB" || fail "Gate B"
}

# ---- Gate C ------------------------------------------------------------------
# gc_deck <deck> <kspace args after pN> <pN> <block before the first run> [<block after it>]
gc_deck() {
  cat > "$1" <<EOF
# run_gridtest.sh Gate C deck (generated)
units           real
atom_style      full
boundary        p p p
bond_style      harmonic
angle_style     harmonic
read_data       $CONFIGS/L40/spce_L40.cfg1.data
pair_style      lj/cut/coul/rbdmk 10.0 5.0
pair_coeff      1 1 0.1553 3.166
pair_coeff      2 2 0.0 0.0
pair_coeff      1 2 0.0 0.0
pair_modify     mix geometric
bond_coeff      1 1000.0 1.0
angle_coeff     1 100.0  109.47
special_bonds   lj/coul 0.0 0.0 0.0
kspace_style    rbdmk 1.0e-3 10.0 25 20 $3 $2
neighbor        2.0 bin
neigh_modify    delay 0 every 1 check yes
timestep        1.0
thermo_style    custom step elong
thermo_modify   norm no
${4:-}
run             0 post no
print           "GATEC elong=\$(elong:%.12g)"
${5:-}
EOF
}
GC_ROWS=()
gc_row() { GC_ROWS+=("$(printf '%-4s %-48s %-5s %s' "$1" "$2" "$3" "$4")"); }
# gc_run <name> <np> -> sets GC_RC and GC_ERR (first ERROR line of log+stdout, or empty).
# GC_KDUMP=<prefix> (optional, per call) sets RBDMK_KDUMP for that run.
gc_run() {
  local name=$1 np=$2
  rm -f "${OUT:?}/${name:?}.log" "${OUT:?}/${name:?}.stdout"
  if [ "$np" = 1 ]; then
    RBDMK_KDUMP="${GC_KDUMP:-}" "$LMP" -in "$OUT/$name.in" -log "$OUT/$name.log" -screen none \
      > "$OUT/$name.stdout" 2>&1
  else
    RBDMK_KDUMP="${GC_KDUMP:-}" "$MPIRUN" -np "$np" "$LMP" -in "$OUT/$name.in" \
      -log "$OUT/$name.log" -screen none > "$OUT/$name.stdout" 2>&1
  fi
  GC_RC=$?
  GC_ERR=$(grep -h "ERROR" "$OUT/$name.log" "$OUT/$name.stdout" 2>/dev/null | head -1)
}
# gc_refuse <case> <description> <np> <expected ERROR substring> <gc_deck args after the deck...>
gc_refuse() {
  local c=$1 desc=$2 np=$3 want=$4; shift 4
  local name="C$c"
  GC_RC=0; GC_ERR=""
  gc_deck "$OUT/$name.in" "$@" || { gc_row "$c" "$desc" FAIL "deck not written"; fail "Gate C case $c (deck)"; return; }
  gc_run "$name" "$np"
  if [ "$GC_RC" -ne 0 ] && [[ "$GC_ERR" == *"$want"* ]]; then
    gc_row "$c" "$desc" PASS "exit $GC_RC${GC_ERR#*ERROR}"
  else
    gc_row "$c" "$desc" FAIL "exit $GC_RC, want ERROR containing \"$want\"; got: ${GC_ERR:-<no ERROR line>}"
    fail "Gate C case $c ($desc)"
  fi
}
gate_c() {
  echo "=== Gate C: near-exact refusals and controls (L=40 cfg1, r_c 10, npl 25) ==="
  GC_ROWS=()
  local npt="fix             1 all npt temp 300.0 300.0 100.0 iso 1.0 1.0 1000.0"
  local dfm="fix             2 all deform 1 x scale 1.01 remap x"
  gc_refuse 1  "near exact head 6"               1 "'near exact' evaluates every mode; omit 'head'" "near exact head 6" 120
  gc_refuse 2a "p -1, near exact"                1 "p must be >= 0" "near exact" -1
  gc_refuse 2b "p -1, near sampled"              1 "p must be >= 0" "near sampled" -1
  gc_refuse 3  "near sampled, p 0, no head"      1 "p must be positive" "near sampled" 0
  gc_refuse 5  "near exact + fix npt iso"        1 "'near exact': the FFT grids are built for one box" "near exact" 120 "$npt"
  gc_refuse 6  "near exact + fix deform"         1 "'near exact': the FFT grids are built for one box" "near exact" 120 "$dfm"
  # 7: control -- `near exact` at np 2 agrees with np 1 at the FP32 decomposition class
  local c7ok=1 c7cmp="" c7ref="" c7dd="" c7rms="" c7rel="" n nm
  gc_deck "$OUT/C7.in" "near exact" 120
  gc_deck "$OUT/C7h.in" "head 9 near sampled" 0
  for nm in C7 C7h; do
    for n in 1 2; do
      cp "$OUT/$nm.in" "$OUT/$nm.n$n.in"
      rm -f "$OUT/$nm.n$n".k.r*.s*
      GC_KDUMP="$OUT/$nm.n$n.k" gc_run "$nm.n$n" "$n"
      { [ "$GC_RC" -eq 0 ] && [ -z "$GC_ERR" ] && grep -q "^GATEC elong=" "$OUT/$nm.n$n.log" \
        && [ -e "$OUT/$nm.n$n.k.r0.s0" ]; } || c7ok=0
    done
    [ -e "$OUT/$nm.n2.k.r1.s0" ] || c7ok=0
    cat "$OUT/$nm.n2".k.r*.s0 > "$OUT/$nm.n2.merged" 2>/dev/null
  done
  if [ $c7ok = 1 ]; then
    c7cmp=$(python3 "$HERE/kdump_compare.py" "$OUT/C7.n1.k.r0.s0" "$OUT/C7.n2.merged") || c7ok=0
    c7ref=$(python3 "$HERE/kdump_compare.py" "$OUT/C7h.n1.k.r0.s0" "$OUT/C7h.n2.merged") || c7ok=0
    c7dd=$(python3 "$HERE/kdump_compare.py" --ddiff "$OUT/C7.n1.k.r0.s0" "$OUT/C7.n2.merged" \
             "$OUT/C7h.n1.k.r0.s0" "$OUT/C7h.n2.merged") || c7ok=0
    echo "$c7cmp" | grep -E '^N=|total-kspace' | sed 's/^/    C7 near exact  np2 vs np1: /'
    echo "$c7ref" | grep -E '^N=|total-kspace' | sed 's/^/    C7 head 9 ref  np2 vs np1: /'
    echo "$c7dd" | sed 's/^/    C7 far-cancelled: /'
    c7rms=$(echo "$c7dd" | sed -n 's/^DDIFF_RMS .* \([0-9.e+-]*\) abs$/\1/p')
    c7rel=$(python3 -c "import sys; print(f'{float(sys.argv[1]) / float(sys.argv[2]):.3e}')" \
              "${c7rms:-nan}" "$NEARRMS_L40") || c7ok=0
    python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) <= 1e-6 else 1)" "${c7rel:-nan}" || c7ok=0
  fi
  if [ $c7ok = 1 ]; then
    gc_row 7 "near exact, mpirun -np 2 vs np 1 (control)" PASS \
      "exit 0, near-only np2-np1 rms ${c7rel} of NEARRMS_L40 (far-cancelled; bound 1e-6)"
  else
    gc_row 7 "near exact, mpirun -np 2 vs np 1 (control)" FAIL \
      "exit $GC_RC ${GC_ERR} near-only np2-np1 rms ${c7rel:-?} of NEARRMS_L40 (far-cancelled; bound 1e-6)"
    fail "Gate C case 7 (control: near exact at np 2 must run and match np 1)"
  fi
  # 4: control -- `exchange tree` is inert under near exact (no sampled tree backend is built)
  gc_deck "$OUT/C4.in" "near exact exchange tree" 120
  rm -f "$OUT"/C4.k.r*.s*
  GC_KDUMP="$OUT/C4.k" gc_run C4 1
  if [ "$GC_RC" -eq 0 ] && [ -z "$GC_ERR" ] && grep -q "RBDMK near field: EXACT" "$OUT/C4.log" \
     && [ -e "$OUT/C7.n1.k.r0.s0" ] && cmp -s "$OUT/C4.k.r0.s0" "$OUT/C7.n1.k.r0.s0"; then
    gc_row 4 "near exact exchange tree, np 1 (control)" PASS \
      "exit 0, EXACT banner, KDUMP byte-identical to case 7's np 1 run"
  else
    gc_row 4 "near exact exchange tree, np 1 (control)" FAIL "exit $GC_RC ${GC_ERR} (or KDUMP differs from C7.n1)"
    fail "Gate C case 4 (control: near exact exchange tree must run as plain near exact)"
  fi
  # 8: control -- the sampled tree backend at one rank still runs
  gc_deck "$OUT/C8.in" "near sampled exchange tree" 120
  gc_run C8 1
  if [ "$GC_RC" -eq 0 ] && [ -z "$GC_ERR" ] && grep -q "^GATEC elong=" "$OUT/C8.log"; then
    gc_row 8 "near sampled exchange tree, np 1 (control)" PASS "exit 0, $(grep -h '^GATEC elong=' "$OUT/C8.log")"
  else
    gc_row 8 "near sampled exchange tree, np 1 (control)" FAIL "exit $GC_RC ${GC_ERR}"
    fail "Gate C case 8 (control: near sampled exchange tree must run)"
  fi
  # 9: control -- p 0 legal under near exact (M16); change_box between runs REBUILDS the grids
  local post
  post=$(cat <<'EOF'
change_box      all x scale 1.01 y scale 1.01 z scale 1.01 remap
pair_style      lj/cut/coul/rbdmk 10.0 5.05
pair_coeff      1 1 0.1553 3.166
pair_coeff      2 2 0.0 0.0
pair_coeff      1 2 0.0 0.0
run             0 post no
print           "GATEC elong=$(elong:%.12g)"
EOF
)
  gc_deck "$OUT/C9.in" "near exact" 0 "" "$post"
  gc_run C9 1
  local nb e1 e2
  nb=$(grep -c "RBDMK near field: EXACT" "$OUT/C9.log")    # "EXACT [MPI box-owner] grid channel"
  e1=$(grep -h "^GATEC elong=" "$OUT/C9.log" | sed -n 1p | sed 's/.*elong=//')
  e2=$(grep -h "^GATEC elong=" "$OUT/C9.log" | sed -n 2p | sed 's/.*elong=//')
  grep -h "RBDMK topology\|RBDMK near field:" "$OUT/C9.log" | sed 's/^/    /'
  if [ "$GC_RC" -eq 0 ] && [ -z "$GC_ERR" ] && [ "$nb" -eq 2 ] && [ -n "$e1" ] && [ -n "$e2" ] \
     && [ "$e1" != "$e2" ]; then
    gc_row 9 "near exact p 0: run 0, change_box x1.01, run 0" PASS "exit 0, grids built ${nb}x, elong $e1 -> $e2"
  else
    gc_row 9 "near exact p 0: run 0, change_box x1.01, run 0" FAIL "exit $GC_RC ${GC_ERR} banners=$nb elong '$e1' -> '$e2'"
    fail "Gate C case 9 (control: change_box between runs must rebuild the grids)"
  fi
  printf 'GATE C  LMP=%s\n%-4s %-48s %-5s %s\n' "$LMP" case description res detail
  printf '%s\n' "${GC_ROWS[@]}"
}

for g in "${GATES[@]}"; do
  case "$g" in
    A) gate_a ;;
    B) gate_b ;;
    C) gate_c ;;
    *) echo "unknown gate $g"; exit 2 ;;
  esac
done
if [ $NFAIL -ne 0 ]; then echo "run_gridtest.sh: $NFAIL FAILURE(S)"; exit 1; fi
echo "run_gridtest.sh: ALL PASS"
