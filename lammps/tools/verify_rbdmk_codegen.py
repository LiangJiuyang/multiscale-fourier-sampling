#!/usr/bin/env python3
"""Assert, FROM THE OBJECT CODE, that an RBDMK production build got the codegen
its flags promised.

    verify_rbdmk_codegen.py --build-dir build-icpx-prod

Run automatically POST_BUILD by cmake/Modules/RBDMKProduction.cmake (and exposed
as `ctest -R rbdmk_codegen`).  Non-zero exit FAILS THE BUILD.

WHY THIS EXISTS, i.e. why the compiler command line is not evidence
====================================================================
Three ways to lose the production codegen, none of which fails a build:

  1. -DRBDMK_ENABLE_SVML missing.  rbdmk_simd.h gates both sincos entry points on
     RBDMK_ENABLE_SVML && __INTEL_LLVM_COMPILER && __AVX512F__.  Without the
     macro icpx falls through to glibc's libmvec.  The build succeeds, the
     numbers are fine, and the "icpx + SVML" column quietly measures glibc --
     and since libmvec is FASTER than fused SVML on the far kernel in isolation
     (0.778 vs 1.194 ns/element) that mistake does not look like a regression,
     it looks like a win.

  2. -qopt-zmm-usage=high missing.  **THE SVML ENTRY-POINT NAME IS UNCHANGED
     APART FROM ITS ISA SUFFIX WHILE THE BODY DROPS FROM 512 TO 256 BITS.**
     Measured: the same rbdmk_far.cpp emits __svml_sincosf8_l9 without the flag
     and __svml_sincosf16_z0 with it.  A check for "some __svml_ symbol", or for
     the substring "sincosf16", CANNOT SEE THE DIFFERENCE.  The ISA suffix is the
     entire signal and is matched in full here.

  3. OMPI_CXX unset under mpicxx.  The wrapper's backend comes from the
     ENVIRONMENT, not from CMakeCache, so it falls back to g++ and the whole
     "icpx" build is gcc.  Caught at configure time by the compiler-id check and
     again here by the absence of any SVML symbol.

WHAT IS CHECKED, PER TRANSLATION UNIT
=====================================
Objects, not the linked executable: the executable's symbol table contains SVML
cores pulled in by the static libsvml for reasons unrelated to the call sites --
that is precisely the "dispatch stub in the symbol table" trap the far-field
review caught in a bench script.  An object's UNDEFINED symbols are its actual
call targets.

  rbdmk_far.cpp   MUST reference __svml_sincosf16_z0     (fused, ISA-pinned, 512-bit)
                  MUST NOT reference any *f8_* form       (256-bit body)
  rbdmk_near.cpp  MUST reference __svml_sincosf16_z0     (fused, ISA-pinned, 512-bit)
                  MUST NOT reference any *f8_* form
                  MUST DEFINE `rbdmk_sincos_f_fused_noinline`
                  i.e. the fused intrinsic must be reached through its
                  OUT-OF-LINE BOUNDARY and not inlined at the call sites

BOTH UNITS NOW WANT THE FUSED FORM, WHICH REVERSES WHAT THIS FILE SAID UNTIL
2026-08-12, AND THE NEAR UNIT CARRIES ONE EXTRA REQUIREMENT THAT IS THE WHOLE
STORY.  The fused `_mm512_sincos_ps` was adopted in rbdmk_near.cpp on 2026-08-11,
miscompiled, and was reverted with the mechanism recorded as "the cos output,
returned through a pointer, does not reach the caller".  THAT DIAGNOSIS WAS WRONG.
The 2026-08-12 fusedtail task measured it: the sincos results are correct to 1
float ulp at every near-tail call site, the pointer never appears in the object
(icpx knows __svml_sincosf16's two-register return ABI and elides it), and what is
destroyed is the CALLER's own float -- `qa`, i.e. (float)q[i], live in a vector
register across the inlined call, reads back as -2.29e-05 where q[i] is -0.8476.
It is a clobber-model fault, not a transcendental fault.  An out-of-line call
boundary fixes it by making the ABI (every xmm/zmm caller-saved) do the work
instead of the compiler's clobber list.

WHICH IS WHY THE BOUNDARY IS CHECKED HERE AND NOT ONLY IN A NUMERICS GATE, AND
THE BASIS FOR IT IS NARROWER THAN IT FIRST LOOKS.  Today an inlined build ALSO
trips the ISA-pin check, because it emits the unsuffixed `__svml_sincosf16` while
the out-of-line form emits `__svml_sincosf16_z0` -- so it is NOT true that nothing
else separates the two shapes, and the boundary check is not the only thing
standing between a production build and the broken form right now.

The boundary check earns its place for a different reason: IT ASSERTS THE SHAPE
DIRECTLY, where the ISA-pin check only observes a SIDE EFFECT of the current
compiler's dispatch behaviour.  icpx already resolves `_z0` statically from the
out-of-line call site; the day a version resolves it from inlined sites too -- an
entirely ordinary improvement -- the pin check goes silent on this axis and the
boundary check becomes the SOLE discriminator.  Note also that FUSED_RE matches
suffixed and unsuffixed alike, so the fused/separate classification never
separated them at all.  A check that depends on a compiler accident is a check
with an expiry date nobody will notice passing.

Routing the near tail through rbdmk_far.cpp's shipping, gate-verified helper does
NOT fix the fault (measured: 50 failures, unchanged) -- the far field is correct
because ITS loops keep no FP scalar live across the call, which is a property of
that caller and does not travel.

THE NEAR TAIL IS NOW ISA-PINNED TOO, and that is a second, smaller finding of the
same task.  The SEPARATE `_mm512_sin_ps`/`_mm512_cos_ps` pair lowered to the
UNSUFFIXED `__svml_sinf16`/`__svml_cosf16` -- SVML's CPUID-dispatch ifaces -- at
every -O level, with and without -qopt-zmm-usage=high, and with -march=native, so
this file used to record that there was "no ISA suffix there to assert".  The
fused form inside the out-of-line boundary emits `__svml_sincosf16_z0`, the pinned
512-bit core, so the near tail can now be held to the same standard as the far
field and both are.  (The old measurement still stands for the opt-out
-DRBDMK_NO_FUSED_SINCOS_NEAR build, and it was never a narrow path: the core the
iface selects on an AVX-512 machine is 512-bit -- `__svml_sinf16_l0` disassembles
to 153 zmm instructions and ZERO ymm.  It also explains a recorded observation:
-qopt-zmm-usage=high moved RBDMK only 1.01-1.02x before the far field became
FP32+SVML, because the near tail was already dispatching 16-lane and the flag had
nothing there to change.)

A NARROW-PATH REJECTION IS NOT THE SAME AS A MISSING-SYMBOL REJECTION and the two
produce different messages, because they have different causes and different
fixes (a dropped -qopt-zmm-usage=high versus a dropped -DRBDMK_ENABLE_SVML).

THE COMPILER IS CHECKED FROM THE OBJECT TOO, not only at configure time, by
reading the .comment producer string ("Intel(R) oneAPI DPC++/C++ Compiler ..."
versus "GCC: ...").  That is the object-level catch for failure mode 3: mpicxx
falling back to g++.

A ZMM-DENSITY CHECK WAS WRITTEN AND THEN REMOVED, and the reason is recorded so
nobody adds it back believing it discriminates.  Measured zmm-instruction counts
in rbdmk_near.cpp.o: 3849 for the production build, 3130 with -DRBDMK_NO_AVX512,
and 353 with -march=x86-64-v2.  It never reaches zero, because the head kernels
carry their own __attribute__((target("avx512f"))) and compile AVX-512 whatever
-march says, and because -march=x86-64-v4 lets the compiler auto-vectorize with
zmm on its own.  No threshold separates "our AVX-512 kernels ran" from "the
optimizer used a wide register somewhere".  The SVML symbol check DOES separate a
wrong -march -- at x86-64-v3 the SVML guard fails on __AVX512F__ and the object
references no __svml_ symbol at all -- so that axis is covered by a check that
actually means something.

THE GRID KERNELS ARE THE ONE PLACE A WIDTH CHECK DOES DISCRIMINATE (2026-10-09,
hybrid DMK Phase 1 Task 5, ruling I14), and the difference from the density check
above is the whole point.  rbdmk_grid.cpp's spread/interp stencils are written in
GCC vector-extension types whose WIDTH IS THE SOURCE: VecT<float,16> and
VecT<double,8|16> are 64- and 128-byte types, and under -march=x86-64-v4 the only
way to lower them without a zmm register is to split them into narrower ones.  So
the check is not "how many zmm in the object" but "does each 512-bit-typed kernel
contain at least one", attributed PER KERNEL from the -g line tables
(`objdump -d -l --inlines`; both kernels are inlined into forward_box /
backward_box at -O3 and own no symbol of their own).  Measured on the production
object: zmm counts 57/144 (float spread/interp, WP=16) and 56-276 for the double
instantiations; ZERO in every kernel when -march is dropped or -mno-avx512f is
appended.  It does NOT fire on -qopt-zmm-usage=low -mprefer-vector-width=256
(measured: identical counts -- explicit 512-bit types are honoured whatever the
preference), and it does NOT fire at -O0 (the kernels go out of line and still use
zmm), which is why rbdmk_grid.cpp.o is ALSO held to the locked-flag check below.
VecT<float,8> is a 32-byte type, lowers to ymm by construction, is not on the
production path (w=9 -> WP=16), and is reported but not required.

BASH/PIPE HAZARDS ARE ABSENT BY CONSTRUCTION -- this is Python, and every
subprocess result is read from its VALUE.  The shell-side siblings of those bugs
(grep -q taking SIGPIPE on a 174 MB archive under `set -eo pipefail`, and a grep
whose legitimate empty result killed the script before any FATAL could print)
are documented in test/rbdmk/slurm/build_rbe_bench.sh.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys

# (source basename, which sincos form this unit must have, required pinned
#  symbol, required out-of-line boundary symbol)
#
# "fused"    -> must call __svml_sincosf16[_isa], must NOT call the separate pair
# "separate" -> must call __svml_sinf16 AND __svml_cosf16, must NOT call the fused
#
# BOTH UNITS ARE NOW "fused" AND BOTH ARE ISA-PINNED, which reverses what this
# file said until 2026-08-12.  The near tail's fused form is correct *behind an
# out-of-line call boundary* and broken inlined; see the header and the block at
# rbdmk_sincos_f in src/KSPACE/rbdmk_simd.h.  rbdmk_near.cpp therefore carries a
# FOURTH requirement: the boundary itself must exist as a DEFINED symbol in the
# object.  It ASSERTS THE SHAPE, which no other check here does -- the ISA-pin
# check happens to fire on an inlined build today, but only because this compiler
# emits the unsuffixed iface from inlined sites, and FUSED_RE matches suffixed and
# unsuffixed alike.  When a future icpx pins _z0 from inlined sites too, this is
# the only check left that can tell the correct shape from the broken one.  See
# the header.
#
# These are the only two translation units with a transcendental in the
# production k-space path; rbdmk_kernels.cpp and rbdmk_tree.cpp reference no
# __svml_ symbol at all and are deliberately not listed, because a unit with
# nothing to assert would make this check look broader than it is.
UNITS = [
    # The far field's boundary is `rbdmk_far_sincos_tile`, checked the same way the
    # near tail's is and for the same reason: `noinline` there is the ONLY thing between
    # the icpx clobber-model fault and a silently wrong far field, there is no build
    # warning when it is removed, gcc cannot express the fault, and the wrong answer is
    # not slower. An `inline` version leaves no defined symbol, so its absence is
    # exactly detectable.
    ("rbdmk_far.cpp",  "fused", "__svml_sincosf16_z0", "rbdmk_far_sincos_tile"),
    ("rbdmk_near.cpp", "fused", "__svml_sincosf16_z0", "rbdmk_sincos_f_fused_noinline"),
]

# The ISA/variant tail is `(_[a-z0-9_]+)?` -- note the INNER UNDERSCORE. It was
# `[a-z0-9]+`, which does not match `_mask_z0`, so a MASKED form evaded every one
# of these patterns: a masked fused sincos in the near tail would have been
# reported as "no SVML sincos at all" instead of as the broken form, and a masked
# 8-lane body would not have counted as narrow. Widened so masked variants are
# CLASSIFIED rather than invisible.
FUSED_RE = re.compile(r"^__svml_sincosf16(_[a-z0-9_]+)?$")
SEPARATE_RE = re.compile(r"^__svml_(sin|cos)f16(_[a-z0-9_]+)?$")
NARROW_RE = re.compile(r"^__svml_[a-z]+f8(_[a-z0-9_]+)?$")

# ---------------------------------------------------------------------------
# THE -fp-model GUARD, and it is an OBJECT-LEVEL detection of the actual harm
# rather than a check that a flag string was typed.
#
# -fp-model=precise is the one locked flag with no natural codegen fingerprint of
# its own, and the hole was real: a trailing
# `-DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -fp-model=fast"` lands AFTER the
# module's flags (and after LAMMPS' own "-fp-model precise"), passes every other
# check here, and destroys the scalar control arm that every measured floor in the
# tree is read against -- because -fapprox-func puts 512-bit SVML back into a
# build compiled with all vector backends switched off.
#
# WHAT IS DETECTABLE. Under -fp-model=precise the ONLY __svml_ symbols an RBDMK
# object references are the ones the SOURCE explicitly writes as intrinsics:
# the FP32 16-lane sincos/sin/cos of rbdmk_sincos_f and rbdmk_far_sincos16_vec,
# and the FP64 8-lane sin/cos of rbdmk_sincos (the oracle path). RE-MEASURED
# 2026-08-12 UNDER THE FUSED NEAR TAIL, same translation unit, same everything
# else (the original measurement was taken under the SEPARATE tail, when this
# object referenced __svml_cosf16/__svml_sinf16 instead; the DELTA, which is what
# the check reads, is unchanged):
#     rbdmk_near.cpp.o, -fp-model=precise
#         __svml_sincosf16_z0
#     rbdmk_near.cpp.o, -fp-model=fast
#         __svml_sincosf16_z0  PLUS  __svml_cos8_z0 __svml_sin8_z0
#         __svml_cos8_mask_z0 __svml_sin8_mask_z0 __svml_fmod8_z0
# The extra symbols are MASKED variants and fmod. No intrinsic in this codebase
# calls either -- `_mm512_mask_storeu_ps` is a STORE, and std::fmod is plain
# scalar C++. They can only appear because a value-unsafe fp-model let the
# compiler replace scalar libm calls with vector SVML. So their presence is a
# positive signature of an unsafe fp-model, and their absence is what precise
# guarantees.
#
# WHY THIS SHAPE AND NOT AN ALLOWLIST OF "GOOD" SYMBOLS: an allowlist would have
# to be updated every time a kernel gains an intrinsic, and the failure mode of a
# stale allowlist is a FALSE ALARM on correct code -- which gets checks deleted.
# A denylist of "symbols no intrinsic can produce" only ever grows when the
# compiler starts doing something new, which is exactly when we want to be told.
FPMODEL_FORBIDDEN_RE = re.compile(r"^__svml_.*(_mask_|fmod)")
SVML_RE = re.compile(r"__svml_[A-Za-z0-9_]+")
PINNED_512 = "_z0"


def die(msg):
    print("=" * 78, file=sys.stderr)
    print("RBDMK PRODUCTION CODEGEN VERIFICATION FAILED", file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    print(msg.rstrip(), file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    sys.exit(1)


def run(cmd):
    """Capture a tool's output.  Failure is fatal and named -- a verifier that
    silently passes because its tool was missing is worse than no verifier.

    `stdout=PIPE, universal_newlines=True` rather than `capture_output=True,
    text=True`: this runs under the system interpreter and Rocky 8 ships Python
    3.6, where both of those keywords are TypeErrors.  A verifier that crashes on
    the build machine is a verifier that gets commented out."""
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, check=False)
    except OSError as e:
        die("could not run %s: %s" % (cmd[0], e))
    if r.returncode != 0:
        die("%s exited %d on %s\n%s" % (cmd[0], r.returncode, cmd[-1], r.stderr))
    return r.stdout


def find_objects(build_dir, basename):
    """Every object built from this source.  ALL of them are checked, not the
    first: LAMMPS builds the same sources into more than one target (the static
    library and, in some configurations, the shared one), and a check that reads
    `find ... | head -1` verifies whichever the filesystem happened to list."""
    hits = []
    want = basename + ".o"
    for root, _dirs, files in os.walk(build_dir):
        for f in files:
            if f == want:
                hits.append(os.path.join(root, f))
    return sorted(hits)


def undefined_svml(obj):
    out = run(["nm", "-u", obj])
    return sorted(set(SVML_RE.findall(out)))


def defines_symbol(obj, needle):
    """Is a symbol whose (mangled) name CONTAINS `needle` DEFINED in this object?

    Matched as a substring of the mangled name on purpose.  The thing being
    checked is `__attribute__((noinline)) inline void
    LAMMPS_NS::rbdmk_sincos_f_fused_noinline(...)`, whose mangled name embeds the
    identifier and its length; pinning the full mangling would make this check
    fail on a signature change that is not the regression it is looking for,
    while the identifier is exactly what must not disappear.

    `nm` without -u so DEFINED symbols are read.  The definition is WEAK (`W`) --
    it is `inline` so one definition serves every TU -- and a check that demanded
    `T` would reject the shipping shape."""
    out = run(["nm", obj])
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ("T", "t", "W", "w") and needle in parts[2]:
            return True
    return False


def producer(obj):
    """The compiler that emitted this object, from its .comment section.
    "Intel(R) oneAPI DPC++/C++ Compiler 2025.0.4 ..." versus "GCC: (Spack GCC)
    13.3.0".  This is the OBJECT-LEVEL catch for the mpicxx/OMPI_CXX fallback:
    CMake's compiler-id check sees through the wrapper at configure time, but a
    build directory can also be reconfigured, or objects can survive a toolchain
    change, and the question "what compiled the thing that is about to be called
    production" deserves an answer from the thing itself."""
    out = run(["readelf", "-p", ".comment", obj])
    for line in out.splitlines():
        m = re.search(r"\]\s+(.*\S)", line)
        if m:
            return m.group(1)
    return ""


# ---------------------------------------------------------------------------
# C0b: THE BUILD ITSELF, NOT ONLY THE TWO SINCOS CALL SITES.
#
# Until 2026-08-13 this file read object SYMBOLS and .comment producer strings and
# nothing else, so its PASS was reachable from builds that were not production
# builds at all.  MEASURED, all with the locked semantics and the SVML macro
# otherwise intact:
#
#     -O0 -g                                                  -> PASS   (wrong)
#     -Og                                                     -> PASS   (wrong)
#     -O3 -march=native (the locked arch replaced)             -> PASS   (wrong)
#     a bare directory holding just the two good icpx objects  -> PASS   (wrong)
#     two good icpx objects + gcc-built rbdmk_*.cpp.o siblings -> PASS   (wrong)
#
# The last one is the sharpest: UNITS lists two of the twelve rbdmk translation
# units, so ten of them could be gcc output and the producer check never looked.
# That is the mpicxx/OMPI_CXX failure this file's own header names as failure mode
# 3, passing through the check written for it.
#
# TWO ADDITIONS CLOSE IT, and both are read from the object rather than from a
# command line someone intended to pass -- which is this file's whole premise:
#
#   1. THE RECORDED COMMAND LINE.  `-frecord-command-line` is now part of the
#      locked set, so every production object carries a `.GCC.command.line`
#      section holding the DRIVER-NORMALIZED flag list.  Normalized is the word
#      that makes this cheap: icpx rewrites both `-fp-model=precise` and
#      `-fp-model precise` to `-ffp-model=precise`, and `-DFOO` to `-D FOO`, so
#      the comparison is token equality and not command-line parsing.  The
#      EFFECTIVE (last-wins) value of each locked family is compared against the
#      locked value, which is what catches a `-O0`, a `-march=native`, and a
#      trailing `-fp-model=fast` on CMAKE_CXX_FLAGS_RELEASE.
#
#      A MISSING SECTION IS A FAILURE, not a skip.  If absence were tolerated,
#      dropping one flag from the locked set would silently disable the check --
#      the vacuous-gate shape this whole file exists against.
#
#   2. THE PRODUCER OF EVERY rbdmk OBJECT, not just the two with a transcendental
#      in them.  main() sweeps `rbdmk_*.cpp.o` under --build-dir and names any
#      that gcc emitted.  UNITS stays at two entries on purpose (a unit with
#      nothing to assert would make the SVML checks look broader than they are);
#      the producer question, unlike the SVML question, applies to all of them.
#
# WHAT IS STILL NOT CHECKED, stated so the scope is not overread: this reads the
# flags the compiler was GIVEN, from a section the compiler wrote.  It is object
# evidence about the build, and it is strictly more than a CMakeCache would be,
# but it is not a claim about what the optimizer then did -- the SVML/ISA/boundary
# checks above remain the only evidence for that.  Vector width is still
# deliberately unchecked EXCEPT in the grid kernels (check_grid below); the reason
# for both halves of that is in the header.
# ---------------------------------------------------------------------------

LOCKED_BEGIN = "RBDMK-LOCKED-FLAGS-BEGIN"
LOCKED_END = "RBDMK-LOCKED-FLAGS-END"


def locked_flags_file():
    """cmake/Modules/RBDMKProduction.cmake, found relative to THIS file.

    The flag VALUES are not restated here.  That module is their only home (see
    its header and test/rbdmk/icpx_flags.sh, which parses the same block from
    shell) and a second copy in the verifier would be a second thing to forget to
    update -- the exact shape that produced the four stale pass counts this
    phase recorded."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "cmake", "Modules",
                        "RBDMKProduction.cmake")


def locked_flags():
    """The locked set, parsed out of the delimited block.  Bounded BY THE
    DELIMITERS for the reason icpx_flags.sh gives: a `set(RBDMK_ICPX_ARCH ...)`
    added later in an example or a conditional must not be read as the value."""
    path = locked_flags_file()
    if not os.path.isfile(path):
        die("the locked flag set has no source to read:\n    %s\n"
            "    That file is the only home of the production flag values.  This "
            "check cannot\n    verify a build against a set it cannot read, and "
            "skipping the check silently is\n    worse than not having it."
            % path)
    vals, inblock = {}, False
    with open(path) as fh:
        for line in fh:
            if LOCKED_BEGIN in line:
                inblock = True
                continue
            if LOCKED_END in line:
                inblock = False
                continue
            if not inblock:
                continue
            m = re.match(r'^set\((RBDMK_ICPX_[A-Z]+)\s+"([^"]*)"\)', line.strip())
            if m:
                vals[m.group(1)] = m.group(2)
    want = ("RBDMK_ICPX_OPT", "RBDMK_ICPX_ARCH", "RBDMK_ICPX_ZMM",
            "RBDMK_ICPX_FPMODEL", "RBDMK_ICPX_SVMLDEF", "RBDMK_ICPX_RECORD")
    missing = [k for k in want if k not in vals]
    if missing:
        die("the locked-flags block in\n    %s\n    is missing: %s\n"
            "    Expected one `set(NAME \"VALUE\")` per line between the %s and "
            "%s\n    delimiters.  Fix the block (or this parser) rather than "
            "hard-coding the flag\n    here, so there is still exactly one home."
            % (path, ", ".join(missing), LOCKED_BEGIN, LOCKED_END))
    return vals


def flag_key(tok):
    """(family, effective value) for one driver token, or None for "not a flag we
    hold an opinion about".  `-fp-model=X` is folded to the driver's own
    normalized `-ffp-model=X` so the locked value and the recorded value are
    spelled the same way."""
    if tok.startswith("-fp-model="):
        tok = "-f" + tok[1:]
    if re.match(r"^-O[0-9a-z]*$", tok):
        return ("-O", tok[2:])
    if "=" in tok:
        k, v = tok.split("=", 1)
        return (k, v)
    return (tok, None)


def recorded_cmdline(obj):
    """The driver command line the compiler recorded into the object, or "".

    readelf exits 0 and warns on stderr for a section that does not exist, so an
    absent section reads as empty stdout -- the VALUE, not the status."""
    out = run(["readelf", "-p", ".GCC.command.line", obj])
    parts = []
    for line in out.splitlines():
        m = re.search(r"^\s*\[\s*\w+\]\s+(.*)$", line)
        if m:
            parts.append(m.group(1))
    return " ".join(parts).strip()


def flag_problems(basename, obj, locked):
    problems = []
    cmdline = recorded_cmdline(obj)
    if not cmdline:
        return ["  NO RECORDED COMMAND LINE: %s has no .GCC.command.line "
                "section, so the\n"
                "    flags it was built with cannot be read from the object.  The "
                "locked set\n"
                "    carries `%s` for exactly this check; without it this "
                "verifier can only\n"
                "    see the two sincos call sites and would PASS on a -O0 build "
                "(measured).\n"
                "    Either the flag was dropped from "
                "cmake/Modules/RBDMKProduction.cmake, or\n"
                "    these objects predate it and the build directory needs to be "
                "rebuilt, or\n"
                "    the object was not emitted by icpx/clang at all (gcc spells "
                "it\n"
                "    -frecord-gcc-switches).  Do not relax this into a skip: a "
                "check that\n"
                "    disappears when a flag disappears is not a check."
                % (basename, locked["RBDMK_ICPX_RECORD"])]

    toks = cmdline.split()

    # EFFECTIVE (last-wins) value per family, which is the semantics the driver
    # itself uses and the reason a trailing -fp-model=fast on
    # CMAKE_CXX_FLAGS_RELEASE beat every other check in this file.
    seen = {}
    for t in toks:
        k, v = flag_key(t)
        seen[k] = v

    expect = []
    for tok in locked["RBDMK_ICPX_OPT"].split():
        expect.append((tok, flag_key(tok)))
    for name in ("RBDMK_ICPX_ARCH", "RBDMK_ICPX_ZMM", "RBDMK_ICPX_FPMODEL",
                 "RBDMK_ICPX_RECORD"):
        expect.append((locked[name], flag_key(locked[name])))

    for spelling, (key, val) in expect:
        if key not in seen:
            problems.append(
                "  LOCKED FLAG ABSENT FROM THE BUILD: %s was compiled without "
                "`%s`.\n"
                "    Read from the object's own recorded command line, which is:\n"
                "      %s\n"
                "    NOTE for -fp-model in particular: icpx's DEFAULT IS "
                "-fp-model=fast, so\n"
                "    'absent' and 'fast' are the same build.  The locked set is "
                "not negotiable\n"
                "    per compile -- re-derive the set (and every measured floor "
                "under it) rather\n"
                "    than dropping a flag."
                % (basename, spelling, cmdline))
        elif seen[key] != val:
            problems.append(
                "  LOCKED FLAG OVERRIDDEN: %s wanted `%s` but the EFFECTIVE "
                "value is `%s%s`.\n"
                "    The LAST occurrence on the command line wins, and the "
                "recorded line is:\n"
                "      %s\n"
                "    The usual cause is a flag list that lands AFTER this "
                "module's --\n"
                "    CMAKE_CXX_FLAGS_<CONFIG> does, so `-D CMAKE_BUILD_TYPE=Debug"
                "` or a\n"
                "    hand-passed -DCMAKE_CXX_FLAGS_RELEASE overrides -O3 and "
                "-fp-model without\n"
                "    changing anything this file used to look at.  A build at "
                "-O0/-Og/-O1 is\n"
                "    not the production build and must not be labelled one, even "
                "though its\n"
                "    sincos call sites are identical (measured: -O0 passed every "
                "other check\n"
                "    here)."
                % (basename, spelling, key,
                   "" if seen[key] is None else "=" + seen[key], cmdline))

    # The SVML macro, tracked in ORDER so a later -U cannot hide behind an
    # earlier -D.  The driver normalizes -DFOO to the two tokens `-D FOO`.
    macro = locked["RBDMK_ICPX_SVMLDEF"]
    defined = False
    i = 0
    while i < len(toks):
        t = toks[i]
        arg = None
        if t in ("-D", "-U") and i + 1 < len(toks):
            arg, i = toks[i + 1], i + 1
        elif t.startswith("-D") or t.startswith("-U"):
            arg = t[2:]
        if arg is not None and arg.split("=")[0] == macro:
            defined = t.startswith("-D")
        i += 1
    if not defined:
        problems.append(
            "  SVML MACRO NOT DEFINED ON THE COMMAND LINE: %s was built without "
            "-D%s.\n"
            "    Recorded line:\n      %s\n"
            "    The symbol-level check for this is 'NO SVML SINCOS AT ALL' "
            "above; this one\n"
            "    names the CAUSE rather than the effect, and it fires even when "
            "some other\n"
            "    path happens to leave an __svml_ reference in the object."
            % (basename, macro, cmdline))
    return problems


def selftest_message_formats():
    """Every %-formatted message literal in THIS FILE must actually format.

    C0, 2026-08-13: `~1 %` inside the far-field boundary message was an
    unescaped conversion, so the one branch that reports an inlined far-field
    sincos raised `TypeError: not enough arguments for format string` instead of
    its 25-line diagnosis -- and, because main()'s loop had no try/except, took
    rbdmk_near.cpp's inspection down with it.  It shipped for 14 commits because
    the fail-first case that covers exactly that branch (test_icpx_guard.sh case
    Er) was RED and the suite has no caller.

    A try/except in main() contains the blast radius but does not find the bug.
    This does: it walks this file's own AST for `<str literal> % (...)`, formats
    each one with as many dummies as the tuple supplies, and reports the ones
    that raise.  Runs in milliseconds and needs no build.  The dummy satisfies
    %s/%r/%d/%f/%x alike, so a numeric conversion is not a false alarm."""

    class Dummy(object):
        def __str__(self):
            return "x"

        def __repr__(self):
            return "x"

        def __int__(self):
            return 0

        def __float__(self):
            return 0.0

        def __index__(self):
            return 0

    import ast
    path = os.path.abspath(__file__)
    try:
        with open(path) as fh:
            tree = ast.parse(fh.read(), filename=path)
    except Exception as e:                                  # noqa: BLE001
        die("the message-format self-test could not read %s: %s\n"
            "    Not skipped: this test is what stands between a diagnostic "
            "branch and a\n    traceback, and a self-test that silently does not "
            "run is the bug it checks for."
            % (path, e))
    bad = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod)):
            continue
        try:
            lit = ast.literal_eval(node.left)
        except Exception:                                   # noqa: BLE001
            continue
        if not isinstance(lit, str):
            continue
        nargs = (len(node.right.elts) if isinstance(node.right, ast.Tuple)
                 else 1)
        try:
            lit % tuple([Dummy()] * nargs)
        except Exception as e:                              # noqa: BLE001
            bad.append("    %s:%d  %s: %s"
                       % (os.path.basename(path), node.lineno,
                          type(e).__name__, e))
    if bad:
        die("BROKEN MESSAGE FORMAT STRING(S) IN THIS VERIFIER:\n%s\n\n"
            "    Each of these is a diagnostic branch that raises instead of "
            "reporting.  The\n"
            "    usual cause is a literal percent sign in prose: inside a "
            "%%-formatted string,\n"
            "    a percent must be DOUBLED.  Fix the literal; do not remove this "
            "self-test.\n"
            "    (This message is itself covered, and on the first run of this "
            "self-test it was\n"
            "    the first thing it caught -- which is the only kind of "
            "fail-first evidence a\n"
            "    self-test can offer.)" % "\n".join(bad))


def check_unit(obj, basename, want_form, require_pinned, require_boundary,
               locked):
    problems = []

    problems += flag_problems(basename, obj, locked)

    prod = producer(obj)
    if "Intel" not in prod:
        problems.append(
            "  NOT COMPILED BY ICPX: %s was emitted by %r.\n"
            "    A production build directory holding gcc objects is the "
            "mpicxx/OMPI_CXX\n"
            "    failure mode: the wrapper reads its backend from the "
            "ENVIRONMENT, not from\n"
            "    CMakeCache, so `export OMPI_CXX=icpx` must be set at CONFIGURE "
            "and BUILD time.\n"
            "    Per the owner's icpx directive gcc is compiles-only and may not "
            "be labelled\n"
            "    the production performance build."
            % (basename, prod or "(no .comment section)"))

    syms = undefined_svml(obj)
    unsafe = [x for x in syms if FPMODEL_FORBIDDEN_RE.match(x)]
    if unsafe:
        problems.append(
            "  VALUE-UNSAFE -fp-model DETECTED: %s references %s.\n"
            "    No intrinsic in this codebase calls a MASKED SVML entry point or "
            "__svml_fmod*\n"
            "    (_mm512_mask_storeu_ps is a store; std::fmod is plain scalar "
            "C++).  These can\n"
            "    only appear when a value-unsafe -fp-model lets the compiler "
            "replace scalar libm\n"
            "    with vector SVML -- i.e. -fapprox-func, which is ON in icpx's "
            "DEFAULT\n"
            "    -fp-model=fast.  The locked set pins -fp-model=precise, and the "
            "reason is not\n"
            "    speed: under `fast` the SCALAR CONTROL ARM (built with every "
            "vector backend\n"
            "    switched off) emits __svml_sinf16_z0/__svml_cosf16_z0, so the "
            "numerics control\n"
            "    every floor in this tree is read against stops being a control.\n"
            "    LIKELY CAUSE: a -fp-model on CMAKE_CXX_FLAGS_RELEASE (or any "
            "flag list that\n"
            "    lands AFTER the module's), since the LAST -fp-model on the "
            "command line wins."
            % (basename, ", ".join(unsafe)))

    fused = [s for s in syms if FUSED_RE.match(s)]
    separate = [s for s in syms if SEPARATE_RE.match(s)]
    narrow = [s for s in syms if NARROW_RE.match(s)]

    if narrow:
        problems.append(
            "  NARROW SVML PATH: %s calls %s.\n"
            "    An 'f8' entry point is a 256-BIT body.  This production build "
            "promises the\n"
            "    16-lane FP32 path and the flag that decides it is "
            "-qopt-zmm-usage=high.\n"
            "    NOTE that the entry-point NAME alone would not have shown this "
            "-- the ISA\n"
            "    suffix is the whole signal, which is why it is matched in full. "
            " Do NOT relax\n"
            "    this check; re-derive the flag set (and every floor under it) "
            "instead."
            % (basename, ", ".join(narrow)))

    if not fused and not separate:
        problems.append(
            "  NO SVML SINCOS AT ALL: %s references no __svml_ sincos symbol.\n"
            "    Either -DRBDMK_ENABLE_SVML did not reach this translation unit, "
            "or -march is\n"
            "    below AVX-512 so the guard's __AVX512F__ leg failed (measured: "
            "at\n"
            "    -march=x86-64-v3 this object references no __svml_ symbol at "
            "all).  The build\n"
            "    SUCCEEDS either way and the 'icpx + SVML' column then silently "
            "measures\n"
            "    glibc's libmvec -- which is FASTER than fused SVML on this "
            "kernel in isolation\n"
            "    (0.778 vs 1.194 ns/element), so the mistake looks like a win, "
            "not a bug.\n"
            "    Symbols actually referenced: %s"
            % (basename, ", ".join(syms) or "(none)"))
    elif separate and fused:
        problems.append(
            "  MIXED SINCOS BACKENDS in %s: fused %s AND separate %s.\n"
            "    One call site did not take the guard.  Every floor here was "
            "derived for a\n"
            "    single backend per build."
            % (basename, ", ".join(fused), ", ".join(separate)))
    elif want_form == "fused" and separate:
        problems.append(
            "  SEPARATE, NOT FUSED: %s calls %s instead of the fused "
            "__svml_sincosf16.\n"
            "    For rbdmk_far.cpp: -DRBDMK_NO_FUSED_SINCOS is set, or the far "
            "field's fused\n"
            "    form was reverted.  It is CORRECT there (test_farvec row B "
            "1.369e-07 /\n"
            "    1.346e-07 at both -O2 and -O3, row F bitwise) and worth 1.44x "
            "on the\n"
            "    transcendental.\n"
            "    For rbdmk_near.cpp: -DRBDMK_NO_FUSED_SINCOS_NEAR is set.  That "
            "opt-out is a\n"
            "    LIVE and CORRECT code path -- it is what the near tail shipped "
            "until\n"
            "    2026-08-12 and run_headvec.sh's `nofused` arm keeps it green -- "
            "but it is\n"
            "    slower on the transcendental, and a build carrying it is not "
            "the production\n"
            "    configuration this check is named after."
            % (basename, ", ".join(separate)))
    elif want_form == "separate" and fused:
        # NO UNIT ASKS FOR "separate" ANY MORE (both are "fused" since
        # 2026-08-12), so this arm is currently unreachable.  It is KEPT, not
        # deleted: want_form is data in the UNITS table, a future unit may be
        # pinned to the separate pair, and a check whose branches are deleted the
        # moment they stop firing cannot be re-enabled by editing one table row.
        problems.append(
            "  FUSED SINCOS IN A UNIT PINNED TO THE SEPARATE FORM: %s calls "
            "%s.\n"
            "    Some unit in the UNITS table is declared \"separate\" and this "
            "object is not.\n"
            "    If that unit is rbdmk_near.cpp, read this file's header: the "
            "fused form there\n"
            "    is correct ONLY behind its out-of-line boundary, so the question "
            "to settle is\n"
            "    which SHAPE it has, not which symbol -- and the boundary check "
            "below is what\n"
            "    settles it."
            % (basename, ", ".join(fused)))

    pinned = [s for s in fused if s.endswith(PINNED_512)]
    if require_pinned and fused and not pinned:
        problems.append(
            "  NOT ISA-PINNED: %s calls %s, expected %s.\n"
            "    This unit is required to reach the ISA-pinned 512-bit core.  An "
            "unsuffixed\n"
            "    name is SVML's CPUID-dispatch iface.  BOTH production units are "
            "pinned since\n"
            "    2026-08-12: rbdmk_far.cpp always was, and rbdmk_near.cpp reaches "
            "the pinned\n"
            "    core once its fused sincos sits inside the out-of-line boundary "
            "-- the same\n"
            "    change that made it correct.  An unsuffixed name here is a real "
            "regression;\n"
            "    the likeliest cause is that the boundary was inlined away, which "
            "the boundary\n"
            "    check reports separately and with the numerics behind it."
            % (basename, ", ".join(fused), require_pinned))

    # THE OUT-OF-LINE BOUNDARY, checked because the symbol name cannot see it.
    #
    # The inlined and the out-of-line fused shapes reference the same
    # __svml_sincosf16 family, so every check above passes for both -- and one of
    # them silently computes near-zero tail coefficients.  What separates them in
    # the object file is whether the boundary function still exists as its own
    # definition.  This is the only check here that asserts a SHAPE rather than a
    # backend, and it is the one that pins the 2026-08-12 fix.
    if require_boundary and fused and not defines_symbol(obj, require_boundary):
        # THE EVIDENCE DIFFERS PER UNIT AND SO DOES THE MESSAGE. Both translation units
        # are held to an out-of-line boundary for the same clobber-model fault, but they
        # were measured separately and the symptoms differ -- a message naming the near
        # tail's symbol while the FAR field failed would send the next reader to the
        # wrong file and the wrong experiment.
        if basename == "rbdmk_far.cpp":
            problems.append(
                "  INLINED FUSED SINCOS IN THE FAR FIELD: %s calls the fused %s\n"
                "    but defines no `%s`, so the intrinsic was INLINED at its call sites\n"
                "    instead of reached through the out-of-line boundary.  THAT SHAPE\n"
                "    MISCOMPILES.  Measured (test_farvec row W plus run_farvec.sh's -O\n"
                "    sweep, icpx 2025.0.4): rbdmk_far_sfpass_avx512 holds FIVE live zmm\n"
                "    across the call (kx, ky, kz and the re/im accumulators) and the apply\n"
                "    pass holds EIGHT.  Inlined, a zero-k mode's structure factor -- which\n"
                "    must be exactly (sum q, 0) -- came out (-2048.0, 0.0) against\n"
                "    (-0.8476, 0.0): wrong by 600x on the real part with the imaginary part\n"
                "    EXACTLY right.  Correct at -O0, wrong at -O1, -O2 and -O3.\n"
                "    Either -DRBDMK_FAR_INLINE_SINCOS is set, or the `noinline` was removed\n"
                "    from rbdmk_far_sincos_tile in src/KSPACE/rbdmk_simd.h, or an LTO/IPO\n"
                "    setting inlined through it.  NOTE THE EVIDENCE ABOVE IS A HISTORICAL\n"
                "    OBSERVATION AND IS NOT CURRENTLY REPRODUCIBLE: an archival sweep of\n"
                "    three kernel shapes x four -O levels x {boundary, none}, including the\n"
                "    exact pre-rebase state the fault was first seen in, came out 24/24\n"
                "    CORRECT on the original node (farrbe-data/\n"
                "    clobber_nonreproduction.ccmlin078.log).  So this check does NOT guard a\n"
                "    demonstrable fault; it pins a SHAPE that costs ~1 %% to keep (1.132 vs\n"
                "    1.119 ns/(mode*atom)) against a fault that was observed once and cannot\n"
                "    be re-derived.  That is why it is worth keeping and why it must not be\n"
                "    described as catching a live defect.  The\n"
                "    sincos RESULTS are correct to 1 float ulp; the fault is the clobber\n"
                "    model, not the transcendental.  A timing table would not catch it:\n"
                "    the wrong answer is not slower."
                % (basename, ", ".join(fused), require_boundary))
        else:
                problems.append(
                "  INLINED FUSED SINCOS IN THE NEAR TAIL: %s calls the fused "
                "%s\n"
                "    but defines no `%s`, so the intrinsic was INLINED at its call "
                "sites\n"
                "    instead of reached through the out-of-line boundary.  THAT SHAPE "
                "MISCOMPILES.\n"
                "    Measured (run_headvec.sh, TAIL-only channel, icpx 2025.0.4): a "
                "caller float\n"
                "    kept live in a vector register across the inlined call is "
                "DESTROYED -- `qa`,\n"
                "    i.e. (float)q[i], reads back as -2.29e-05 where q[i] is -0.8476 "
                "-- and the\n"
                "    tail's injected coefficients collapse to ~4e-05 of the legacy "
                "chain, reported\n"
                "    as relRMS 1.000e+00 at -O1/-O2/-O3 and 0.000e+00 at -O0.  The "
                "sincos RESULTS\n"
                "    are correct to 1 float ulp; the fault is the clobber model, not "
                "the\n"
                "    transcendental.  Either -DRBDMK_FUSED_SINCOS_NEAR_INLINED is "
                "set, or the\n"
                "    `noinline` attribute was removed from "
                "rbdmk_sincos_f_fused_noinline in\n"
                "    src/KSPACE/rbdmk_simd.h, or an LTO/IPO setting inlined through "
                "it.  NOTE that\n"
                "    a LAMMPS-level timing table would NOT catch this: the broken "
                "tail computes\n"
                "    near-zeros, which is FASTER, so it reads as a ~1.4 %% win."
                % (basename, ", ".join(fused), require_boundary))
    note = ""
    unpinned = [x for x in (fused + separate) if not x.endswith(PINNED_512)]
    if unpinned and not require_pinned:
        note = ("  note: %s calls the unsuffixed dispatch iface(s) %s. Expected "
                "for this TU\n"
                "        and NOT a narrow path -- the core selected on an "
                "AVX-512 machine is\n"
                "        512-bit (measured: __svml_sinf16_l0 is 153 zmm "
                "instructions, 0 ymm).\n"
                "        See this file's header."
                % (basename, ", ".join(unpinned)))
    return problems, ("%-16s %-46s %s" %
                      (basename, ", ".join(syms) or "(no __svml_ symbol)",
                       prod.split("(")[0].strip())), note


# ---------------------------------------------------------------------------
# THE GRID-KERNEL WIDTH CHECK (ruling I14; see the header for why this one
# discriminates where the old density check did not).
#
# Attribution is by DWARF inline info, not by symbol: at -O3 spread_atoms<WP> and
# interp_atoms<WP> are inlined into forward_box/backward_box and have no symbol.
# `objdump -l --inlines` prints, before each instruction, the innermost function
# (a "name():" header that persists until the function changes) and the whole
# "inlined by ... (mangled)" chain (re-printed for every inlined instruction).
# An instruction belongs to a kernel if the kernel's mangled name is the current
# header, the current label (an out-of-line build, e.g. -O0), or in its chain.
# Mangled names are matched so the class arguments (f/d) and WP come out exactly.
# ---------------------------------------------------------------------------
GRID_UNIT = "rbdmk_grid.cpp"
GRID_KERNEL_RE = re.compile(r"RbdmkGridLevelI([fd])([fd])E12(spread|interp)_atomsILi(\d+)E")
GRID_ELEM_BYTES = {"f": 4, "d": 8}
# The two explicit class instantiations (rbdmk_grid.cpp: <float,float> production,
# <double,double> oracle) x both kernels x both row widths.  A kernel is REQUIRED
# to use zmm iff its VecT is at least 64 bytes; spread's vector type is VecT<TF,WP>
# and interp's VecT<T,WP>, and TF == T in both instantiations.
GRID_KERNELS = [(c, k, wp) for c in ("f", "d") for k in ("spread", "interp") for wp in (8, 16)]
_INSN_RE = re.compile(r"^\s+[0-9a-f]+:\s+\S")
# THE objdump MUST READ icpx's DWARF 5 INLINE INFO, and binutils 2.30 (Rocky 8's
# /usr/bin/objdump) DOES NOT: it accepts --inlines, prints line numbers, and
# attributes ZERO instructions to either kernel (measured on worker6060,
# 2026-10-09; the check then fails as GRID KERNEL NOT FOUND, which is loud but
# names the wrong cause).  2.35 (Rocky 9) and 2.43.1 (module binutils/2.43.1)
# both attribute identically.  So the tool is RBDMK_OBJDUMP when set (icpx_flags.sh's
# rbdmk_icpx_env exports it from binutils/2.43.1) and `objdump` otherwise, and its
# version is checked up front with its own message.
OBJDUMP = os.environ.get("RBDMK_OBJDUMP") or "objdump"
OBJDUMP_MIN = (2, 35)


def check_objdump_version():
    out = run([OBJDUMP, "--version"])
    first = out.splitlines()[0] if out else ""
    m = re.search(r"(\d+)\.(\d+)", first.split(")")[-1] if ")" in first else first)
    ver = (int(m.group(1)), int(m.group(2))) if m else None
    if ver is None or ver < OBJDUMP_MIN:
        die("OBJDUMP TOO OLD FOR THE GRID CHECK: %s reports %r.\n"
            "    The grid-kernel width check attributes instructions to spread_atoms /\n"
            "    interp_atoms through the -g inline info, and binutils < %d.%d cannot read\n"
            "    the DWARF 5 that icpx emits (measured: binutils 2.30 attributes ZERO\n"
            "    instructions).  Use a newer objdump -- `module load binutils/2.43.1` and\n"
            "    export RBDMK_OBJDUMP=$(command -v objdump); test/rbdmk/icpx_flags.sh's\n"
            "    rbdmk_icpx_env does this for the production build.  Do not skip the check."
            % (OBJDUMP, first, OBJDUMP_MIN[0], OBJDUMP_MIN[1]))
    return first
_LABEL_RE = re.compile(r"^[0-9a-f]+ <(.*)>:$")


def grid_kernel_counts(obj):
    """{(cls, kernel, WP): [n_insn, n_zmm_insn, n_ymm_insn]} for one object."""
    out = run([OBJDUMP, "-d", "--no-show-raw-insn", "-l", "--inlines", obj])
    counts = {}
    cur, chain = set(), set()
    for line in out.splitlines():
        m = _LABEL_RE.match(line)
        if m:
            cur, chain = set(GRID_KERNEL_RE.findall(m.group(1))), set()
            continue
        if line.startswith("inlined by "):
            chain |= set(GRID_KERNEL_RE.findall(line))
            continue
        if _INSN_RE.match(line):
            for key in cur | chain:
                c = counts.setdefault((key[0], key[2], int(key[3])), [0, 0, 0])
                c[0] += 1
                c[1] += "%zmm" in line
                c[2] += "%ymm" in line
            chain = set()
            continue
        if line.endswith("():") or line.endswith(":") and "(" in line:
            cur = set(GRID_KERNEL_RE.findall(line))
    return counts


def check_grid(obj, locked):
    # THE LOCKED FLAGS TOO, read back from this object like UNITS'.  The width check
    # alone cannot see an -O0 grid object (measured: an -O0 rbdmk_grid.cpp.o keeps
    # its kernels out of line with 12..75 zmm each, and before this line the whole
    # verifier PASSED on it); the recorded command line can.
    problems, lines = flag_problems(GRID_UNIT, obj, locked), []
    counts = grid_kernel_counts(obj)
    for cls, kern, wp in GRID_KERNELS:
        vbytes = GRID_ELEM_BYTES[cls] * wp
        required = vbytes >= 64
        n, nz, ny = counts.get((cls, kern, wp), (0, 0, 0))
        name = "RbdmkGridLevel<%s>::%s_atoms<%d>" % (
            "float,float" if cls == "f" else "double,double", kern, wp)
        lines.append("    %-46s %3d-byte VecT  insn %4d  zmm %4d  ymm %4d  %s"
                     % (name, vbytes, n, nz, ny,
                        ("REQUIRED zmm" if required else "ymm by type, not required")))
        if not required:
            continue
        if n == 0:
            problems.append(
                "  GRID KERNEL NOT FOUND: no instruction of %s could be attributed to it\n"
                "    in %s.  The attribution reads the -g line tables (objdump -l --inlines);\n"
                "    an object without debug info, or a renamed/removed kernel, leaves this\n"
                "    check with nothing to inspect -- which must not read as a pass.  The\n"
                "    locked -O3 -g keeps the line tables; if the kernel was renamed, update\n"
                "    GRID_KERNEL_RE here." % (name, obj))
        elif nz == 0:
            problems.append(
                "  NARROW GRID KERNEL: %s (a %d-byte VecT) contains %d instructions and\n"
                "    NO zmm register use (%d ymm).  Its vector type is 512-bit or wider BY\n"
                "    SOURCE, so under -march=x86-64-v4 zero zmm means it was split into\n"
                "    narrower registers: -march dropped or lowered, -mno-avx512f appended,\n"
                "    or a vector-width preference that the type no longer overrides.\n"
                "    Measured: 0 zmm in every grid kernel with -march omitted and with\n"
                "    -mno-avx512f appended; 57..276 in the production object.  The grid\n"
                "    channel's np=1 cost table is only valid for the 512-bit lowering."
                % (name, vbytes, n, ny))
    return problems, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-dir", required=True)
    # --expect-zmm-usage IS GONE, not silently kept. It only ever interpolated a
    # string into one error message; nothing enforced it, so a caller passing
    # `--expect-zmm-usage low` would have been told "expected low" while the check
    # still demanded the 512-bit body. An option that looks like a knob and is not
    # one is worse than no option. The ACTUAL enforcement is the ISA-suffix match
    # (an f8 body fails NARROW_RE) and it is not configurable on purpose.
    args = ap.parse_args()

    for tool in ("nm", "readelf", OBJDUMP):
        if not shutil.which(tool):
            die("%s is not on PATH, so this check cannot run.  A verifier that "
                "skips a check\nsilently is worse than no verifier -- install "
                "binutils rather than removing it." % tool)

    # BEFORE ANY OBJECT IS READ, because this is the check that would have caught
    # C0 and it needs neither a build nor a tool on PATH.
    selftest_message_formats()

    if not os.path.isdir(args.build_dir):
        die("no such build directory: %s" % args.build_dir)

    locked = locked_flags()

    print("RBDMK codegen verification: %s" % args.build_dir)
    all_problems, lines, notes = [], [], []
    for basename, want_form, require_pinned, require_boundary in UNITS:
        objs = find_objects(args.build_dir, basename)
        if not objs:
            all_problems.append(
                "  MISSING OBJECT: no %s.o under %s.\n"
                "    This unit is part of the production k-space solver; if it "
                "was not compiled,\n"
                "    the binary is not the thing this check was written for."
                % (basename, args.build_dir))
            continue
        for obj in objs:
            # ONE UNIT'S BUG MUST NOT MASK THE OTHER'S INSPECTION. C0: an
            # unescaped `%` in the far-field boundary message raised TypeError
            # out of UNITS[0], and because this loop had no handler
            # rbdmk_near.cpp -- UNITS[1] -- was never inspected at all. A build
            # with BOTH boundaries inlined reported a Python traceback about
            # neither. The handler turns a verifier bug into a NAMED FAILURE
            # (still non-zero exit, still fails the build) instead of a
            # traceback, and selftest_message_formats() above is what finds the
            # bug rather than containing it.
            try:
                p, line, note = check_unit(obj, basename, want_form,
                                           require_pinned, require_boundary,
                                           locked)
            except SystemExit:
                raise
            except Exception as e:                          # noqa: BLE001
                import traceback
                all_problems.append(
                    "  THIS VERIFIER RAISED WHILE INSPECTING %s (%s):\n"
                    "    %s: %s\n%s\n"
                    "    That is a bug in tools/verify_rbdmk_codegen.py, not "
                    "necessarily in the\n"
                    "    build -- but it is reported as a FAILURE because an "
                    "inspection that did\n"
                    "    not complete is not a pass.  Fix the verifier, then "
                    "re-run; do not\n"
                    "    label this build production in the meantime."
                    % (basename, obj, type(e).__name__, e,
                       "".join("      " + l for l in
                               traceback.format_exc().splitlines(True))))
                continue
            all_problems += p
            lines.append("  " + line)
            if note:
                notes.append(note)

    # THE GRID KERNELS' VECTOR WIDTH (ruling I14).  Every rbdmk_grid.cpp.o under
    # the build dir, like UNITS; a missing object is a failure, not a skip.
    gobjs = find_objects(args.build_dir, GRID_UNIT)
    odver = check_objdump_version()
    if not gobjs:
        all_problems.append(
            "  MISSING OBJECT: no %s.o under %s.\n"
            "    The exact near-field grid channel is part of the production k-space\n"
            "    solver; its kernel-width check cannot be skipped." % (GRID_UNIT, args.build_dir))
    for obj in gobjs:
        try:
            p, glines = check_grid(obj, locked)
        except SystemExit:
            raise
        except Exception as e:                              # noqa: BLE001
            all_problems.append(
                "  THIS VERIFIER RAISED WHILE INSPECTING %s (%s): %s: %s\n"
                "    A verifier bug, reported as a FAILURE: an inspection that did not\n"
                "    complete is not a pass." % (GRID_UNIT, obj, type(e).__name__, e))
            continue
        all_problems += p
        lines.append("  %-16s grid kernels (per-kernel zmm, attributed from -g inline info by %s):"
                     % (GRID_UNIT, odver))
        lines += glines

    # EVERY rbdmk OBJECT'S PRODUCER, not just the two in UNITS. C0b: a directory
    # holding the two good icpx objects next to gcc-built rbdmk_kernels.cpp.o and
    # rbdmk_treegeom.cpp.o PASSED (measured), i.e. ten of the twelve translation
    # units could be the mpicxx/OMPI_CXX gcc fallback and nothing looked.
    others = []
    for root, _dirs, files in os.walk(args.build_dir):
        for f in files:
            if (f.startswith("rbdmk") and f.endswith(".cpp.o")
                    and f not in [u[0] + ".o" for u in UNITS]):
                others.append(os.path.join(root, f))
    foreign = []
    for obj in sorted(others):
        prod = producer(obj)
        if "Intel" not in prod:
            foreign.append("      %s  <- %s"
                           % (os.path.basename(obj),
                              prod or "(no .comment section)"))
    if foreign:
        all_problems.append(
            "  NON-ICPX rbdmk OBJECTS IN A PRODUCTION BUILD DIRECTORY:\n%s\n"
            "    UNITS above lists the two translation units with a "
            "transcendental in them,\n"
            "    so every other rbdmk_*.cpp could be gcc output and the SVML "
            "checks would\n"
            "    never notice.  The producer question applies to all of them: "
            "under mpicxx\n"
            "    the backend comes from OMPI_CXX in the ENVIRONMENT, so a "
            "partially-rebuilt\n"
            "    tree, or a reconfigure without `export OMPI_CXX=icpx`, leaves "
            "exactly this\n"
            "    mixture.  Rebuild from clean with the icpx environment set."
            % "\n".join(foreign))
    elif others:
        lines.append("  %-16s %d further rbdmk object(s), all icpx-emitted"
                     % ("(producer sweep)", len(others)))

    for line in lines:
        print(line)
    for note in notes:
        print(note)

    if all_problems:
        die("\n\n".join(all_problems) +
            "\n\nThis build must NOT be used as, or labelled, a production icpx "
            "binary.\nThe locked flag set lives in "
            "cmake/Modules/RBDMKProduction.cmake; fix the build,\nnot this "
            "check.")
    # THE PASS LINE STATES ITS SCOPE. C0b: "mandatory post-build object-code
    # verification" reads as more than this does. It verifies the two sincos call
    # sites, the -fp-model denylist, the recorded locked flags, and the producer
    # of every rbdmk object, and the vector width of the grid kernels ONLY. It does
    # NOT verify vector width elsewhere (deliberate, see the header) or anything
    # about non-rbdmk translation units.
    print("RBDMK codegen verification: PASS\n"
          "  sincos      : fused 16-lane SVML, no 256-bit f8 path, both units "
          "ISA-pinned to %s\n"
          "  shape       : BOTH units' fused sincos behind their own out-of-line "
          "boundary\n"
          "                (`%s`, `%s`), which is what makes each correct\n"
          "  flags       : the locked set, read back from each object's own "
          "recorded\n"
          "                command line (effective last-wins values)\n"
          "  producer    : every rbdmk_*.cpp.o in this directory was emitted by "
          "icpx\n"
          "  grid        : every 512-bit-typed spread/interp kernel in %s uses zmm,\n"
          "                and that object carries the locked flags\n"
          "  NOT checked : vector width anywhere else (no threshold discriminates -- "
          "see this\n"
          "                file's header), and any translation unit that is not "
          "rbdmk_*.cpp"
          % (UNITS[0][2], UNITS[0][3], UNITS[1][3], GRID_UNIT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
