###############################################################################
# RBDMK PRODUCTION BUILD MODE -- THE AUTHORITATIVE HOME OF THE LOCKED ICPX FLAGS
###############################################################################
#
#   cmake -S cmake -B build-icpx-prod -D RBDMK_PRODUCTION_BUILD=ON \
#         -D BUILD_MPI=on -D BUILD_OMP=off -D PKG_KSPACE=on \
#         -D CMAKE_BUILD_TYPE=Release
#   cmake --build build-icpx-prod -j
#
# OWNER DIRECTIVE (2026-08-11, xgao; ledger "OWNER DIRECTIVE icpx"): the
# production compiler is FIXED TO ICPX and is optimized for alone. gcc is
# DEMOTED TO COMPILES-ONLY -- it must still build, and NO PERFORMANCE CLAIM may
# be made from it. The scalar/portable arm is RETAINED as the numerics control
# and as RED infrastructure. There is no dual-compiler vector engineering.
#
# THE INVARIANT THIS MODULE EXISTS TO ENFORCE:
#   "production icpx" is a VERIFIED PROPERTY OF THE OBJECT CODE, not a compiler
#   command line someone intended to pass.
# Every one of the three ways to lose it is silent -- none fails a build:
#   * -DRBDMK_ENABLE_SVML missing   -> icpx falls through to the libmvec branch
#                                      and the "icpx + SVML" column measures glibc
#   * -qopt-zmm-usage=high missing  -> the SVML entry-point name is UNCHANGED
#                                      apart from its ISA suffix while the body
#                                      drops from 512 to 256 bits
#   * OMPI_CXX unset under mpicxx   -> the whole "icpx" build is gcc
# So configure-time checks the compiler and the flags, and POST-BUILD inspects
# the objects (tools/verify_rbdmk_codegen.py) and FAILS THE BUILD if the codegen
# is not what the flags promised.
#
# THIS FILE IS THE ONLY PLACE THE FLAG VALUES ARE WRITTEN. Shell consumers read
# them back out of the delimited block below (test/rbdmk/icpx_flags.sh parses it
# and aborts if the block or any name is missing), so the numerics gates compile
# their standalone translation units with the same FP semantics production ships
# without a second copy of the list existing anywhere.
#
#==============================================================================
# THE FLAGS, AND THE MEASUREMENT BEHIND EACH ONE (all 2026-08-11)
#==============================================================================
# Two of these were CHOICES and were decided by measurement. Those measurements
# are DESIGN measurements -- light, paired, 5 interleaved reps, one deck
# (in.scale, L=80, frozen configuration, Pair as the must-be-constant control),
# worker6060 / Ice Lake. They are not publication numbers and must not be quoted
# as performance results.
#
#  -O3 -g
#      -g is free at -O3 and every profile in this campaign needs symbols.
#
#  -march=x86-64-v4                                          [CHOSEN, MEASURED]
#      Alternative: -march=native. With -qopt-zmm-usage=high PINNED, native buys
#      nothing and costs node-class portability.
#          medians, ms/step        Kspace     Pair      Total
#          v4     + precise        129.285   252.200   385.118
#          native + precise        129.885   253.100   385.903
#      native is 0.46 % SLOWER on Kspace -- inside the Pair control's own 0.48 %
#      spread across the same runs, i.e. no difference to find.
#      THE SYMBOL EVIDENCE IS THE PART THAT IS NOT NOISE: on both Intel node
#      classes -march=native and -march=x86-64-v4 emit the SAME SVML body
#      (__svml_sincosf8_l9 without the zmm flag, __svml_sincosf16_z0 with it).
#      -march is NOT the lane-width lever it was once believed to be; it was only
#      ever flipping -qopt-zmm-usage as a SIDE EFFECT on AMD Genoa, where znver4
#      defaults that setting HIGH (rbebench-report.md section 2).
#      So: v4, because Genoa (worker7394, 96c) and Ice Lake (worker6060, 64c)
#      both run these binaries and one build must serve both. Timings remain
#      non-comparable ACROSS node classes: build and run in the same place.
#
#  -qopt-zmm-usage=high                                  [PINNED, NOT OPTIONAL]
#      The single flag that decides SVML's lane width. icpx defaults it LOW on
#      Intel AVX-512 targets (the 512-bit license-downclocking heuristic) and
#      HIGH for znver4. Worth 2.4-3.8x on sincos-bound FP32 kernels, and 1.23x on
#      RBDMK's Kspace since the far field became FP32+SVML (1.01-1.02x before).
#      Verified from the object, never from the flag: see requirement 3.
#
#  -fp-model=precise                                         [CHOSEN, MEASURED]
#      Alternative: icpx's DEFAULT, which IS -fp-model=fast -- verified from the
#      driver expansion, `fast` and no flag produce identical command lines.
#      `precise` differs by dropping -fapprox-func, -funsafe-math-optimizations,
#      -freciprocal-math, -fno-signed-zeros, -mreassociate and flush-to-zero
#      denormals, and by moving -ffp-contract from fast to on.
#
#      THE DECISION IS STRUCTURAL, NOT A TIMING DELTA, AND IT IS ABOUT THE
#      CONTROL ARM THE DIRECTIVE EXPLICITLY RETAINS. Compiled with EVERY vector
#      backend switched off (-DRBDMK_NO_AVX512 -DRBDMK_NO_LIBMVEC and NO
#      -DRBDMK_ENABLE_SVML), so the transcendental MUST be std::sin/std::cos:
#          scalar arm, rbdmk_near.cpp, -fp-model=fast
#              __svml_sinf16_z0 __svml_cosf16_z0 __svml_sin8_z0 __svml_cos8_z0
#              __svml_fmod8_z0 (+ masked variants)
#          scalar arm, rbdmk_near.cpp, -fp-model=precise
#              (none)
#      Under the default, -fapprox-func puts 512-bit SVML BACK INTO THE SCALAR
#      ARM. The retained "numerics control" would be a vector-SVML arm wearing a
#      scalar label -- the same class of silent mislabelling the far-field review
#      caught when `CXX=icpx ./run_farvec.sh` measured libmvec for a whole
#      campaign under an SVML label. Every floor in this tree is read against
#      that control; a control that is not a control cannot be re-derived into.
#
#      AND IT IS ALSO 15 % FASTER, which was not expected and is not why it was
#      chosen. Genoa worker7394, np=8, 7 interleaved reps, medians ms/step, BOTH
#      arms on correct code (measured with the SEPARATE near-tail sincos, i.e. what
#      -DRBDMK_NO_FUSED_SINCOS_NEAR selects today; the near tail took the fused
#      form on 2026-08-12 and this -fp-model row has NOT been re-measured under
#      it -- the axis is global FP semantics and nothing suggests it interacts,
#      but that is an expectation, not a measurement), differing in
#      -fp-model and nothing else:
#          precise                 Kspace 12.060   Pair 23.768   Total 34.518
#          fast                    Kspace 13.928   Pair 23.309   Total 36.041
#      = fast is 15.5 % SLOWER on Kspace and 4.4 % slower overall, against
#      per-arm Kspace spreads of 0.9 % and 1.4 % -- far outside the noise.
#      NOTE Pair is 1.9 % FASTER under `fast`, so Pair CANNOT serve as the
#      must-be-constant control column on this axis (-fp-model is global and moves
#      every kernel). It does establish that the Kspace regression is not a
#      machine-wide slowdown.
#      CORRECTION ON RECORD: an earlier LAMMPS-level A/B here reported 1.09 % and
#      was a NULL EXPERIMENT -- LAMMPS' own cmake/CMakeLists.txt appends
#      "-fp-model precise" for every IntelLLVM build, AFTER anything in
#      CMAKE_CXX_FLAGS, so both arms compiled precise. The override has to go in
#      CMAKE_CXX_FLAGS_RELEASE, and the compile line must be read from
#      <build>/CMakeFiles/lammps.dir/flags.make rather than from CMakeCache.
#      ACCURACY CROSS-CHECK, one representative row: test_farvec row B (the FP32
#      far floor against the FP64 oracle) is identical to every printed digit
#      under both -- pot 1.369e-07 / force 1.346e-07 -- and identical again at
#      -O2 and -O3, which is why the gates may keep building at -O2.
#
#  -DRBDMK_ENABLE_SVML                                            [REQUIRED]
#      rbdmk_simd.h gates BOTH sincos entry points on
#          RBDMK_ENABLE_SVML && __INTEL_LLVM_COMPILER && __AVX512F__
#      Defined HERE, by CMake, rather than inherited from a shell environment
#      (requirement 2). Dropping it does not fail the build; it silently selects
#      glibc's libmvec, and since libmvec is FASTER than fused SVML on the far
#      kernel in isolation (0.778 vs 1.194 ns/element) the mistake does not even
#      look like a regression -- it looks like a win.
#
# DELIBERATELY NOT IN THE SET
#   -ipo / -flto           unmeasured, and it would make the per-OBJECT codegen
#                          assertions meaningless (the objects stop being the
#                          thing that runs). Add it only WITH a verification
#                          strategy that survives it.
#                          SINCE 2026-08-12 THERE IS A SECOND, HARDER REASON: the
#                          near tail's fused sincos is correct only because it
#                          sits behind an out-of-line call boundary
#                          (rbdmk_sincos_f_fused_noinline in rbdmk_simd.h), and a
#                          link-time inliner is exactly the thing that could
#                          dissolve it. The `noinline` attribute is supposed to
#                          survive LTO; that has NOT been verified in this tree,
#                          and the numerics gate that would catch it
#                          (run_headvec.sh) does not build through LTO either.
#   -qmkl                  RBDMK needs no MKL. rbe.cpp does; that belongs to
#                          test/rbdmk/slurm/build_rbe_bench.sh, not to production.
#   -xHost / -xCORE-AVX512 supersets of v4 with native's portability cost and no
#                          measured gain.
###############################################################################

option(RBDMK_PRODUCTION_BUILD
       "RBDMK production build: require icpx, apply the locked flags, and verify the emitted codegen"
       OFF)

# --- RBDMK-LOCKED-FLAGS-BEGIN ------------------------------------------------
# PARSED BY test/rbdmk/icpx_flags.sh. Keep one `set(NAME "VALUE")` per line and
# keep the delimiters; that script aborts if the block or any name is missing,
# so this format is load-bearing and not cosmetic.
set(RBDMK_ICPX_OPT     "-O3 -g")
set(RBDMK_ICPX_ARCH    "-march=x86-64-v4")
set(RBDMK_ICPX_ZMM     "-qopt-zmm-usage=high")
set(RBDMK_ICPX_FPMODEL "-fp-model=precise")
set(RBDMK_ICPX_SVMLDEF "RBDMK_ENABLE_SVML")
set(RBDMK_ICPX_RECORD  "-frecord-command-line")
# --- RBDMK-LOCKED-FLAGS-END --------------------------------------------------
#
# -frecord-command-line IS NOT A SEMANTICS FLAG AND IT IS NOT OPTIONAL EITHER.
# Added 2026-08-13 to close C0b: until then the codegen verifier read only object
# SYMBOLS and .comment producer strings, so it PASSED on `-O0 -g`, on `-Og`, on
# `-march=native`, and on a bare directory holding two hand-compiled objects --
# all measured. The two sincos call sites are identical in every one of those
# builds, which is why the check could not see them.
#
# This flag makes icpx write the DRIVER-NORMALIZED command line into a
# `.GCC.command.line` section of each object, and the verifier reads the
# EFFECTIVE (last-wins) value of every locked family back out of it. It is still
# object evidence, which is this module's whole premise -- the flags are read from
# what the compiler recorded, not from a CMakeCache someone could have edited or a
# command line someone intended to pass.
#
# Normalization is what makes the comparison exact rather than a parse: icpx
# rewrites `-fp-model precise` AND `-fp-model=precise` to `-ffp-model=precise`,
# and `-DFOO` to the two tokens `-D FOO`. Verified on this compiler
# (2025.0.4) against the real LAMMPS flag line, which contains BOTH spellings of
# -fp-model and two `-O3`s.
#
# COST: none measurable. It changes no codegen; it appends a string section to
# each .o. gcc spells the equivalent `-frecord-gcc-switches`, which is why it is
# not in the gate flag sets -- the gates compile with icpx or gcc and do not run
# the verifier.

if(RBDMK_PRODUCTION_BUILD)
  include(CheckCXXCompilerFlag)

  #===========================================================================
  # Requirement 1 + 4: icpx REQUIRED, gcc/clang REJECTED.
  #===========================================================================
  # The check is on the COMPILER ID, not on the executable name, because the
  # recorded way this goes wrong is `mpicxx` -- whose backend comes from OMPI_CXX
  # and not from CMakeCache. With OMPI_CXX unset the wrapper falls back to g++,
  # __INTEL_LLVM_COMPILER goes undefined, and a "production icpx" directory fills
  # up with gcc objects. CMake's IntelLLVM id is derived from the preprocessor,
  # so it sees through the wrapper.
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR
      "RBDMK_PRODUCTION_BUILD=ON requires the Intel LLVM compiler (icpx), but "
      "CMAKE_CXX_COMPILER_ID is '${CMAKE_CXX_COMPILER_ID}' "
      "(${CMAKE_CXX_COMPILER}).\n"
      "  Per the owner's icpx directive gcc is COMPILES-ONLY: it must keep "
      "building this tree, but it may not be labelled the production "
      "performance build. Configure without RBDMK_PRODUCTION_BUILD for a "
      "development/portability build.\n"
      "  If you meant to use icpx through mpicxx, remember that the wrapper "
      "reads OMPI_CXX from the ENVIRONMENT and not from CMakeCache:\n"
      "      module load gcc/13.3.0 intel-oneapi-compilers/2025.0.4 openmpi/4.1.8\n"
      "      export PATH=\"\$CMPLR_ROOT/bin:\$PATH\"   # the module sets CMPLR_ROOT, not PATH\n"
      "      export OMPI_CXX=icpx OMPI_CC=icx")
  endif()

  #===========================================================================
  # Requirement 2: every locked flag must be ACCEPTED, checked one at a time.
  #===========================================================================
  # One at a time so the FATAL_ERROR names the flag that failed. -qopt-zmm-usage
  # is checked with -Werror because icpx WARNS rather than errors on an unknown
  # -q option, which would let the single most important flag in the set be
  # dropped by a compiler upgrade without anything failing.
  set(_rbdmk_locked_flags
      "${RBDMK_ICPX_ARCH}" "${RBDMK_ICPX_ZMM}" "${RBDMK_ICPX_FPMODEL}")
  set(_i 0)
  foreach(_flag IN LISTS _rbdmk_locked_flags)
    math(EXPR _i "${_i}+1")
    set(CMAKE_REQUIRED_FLAGS "-Werror")
    check_cxx_compiler_flag("${_flag}" RBDMK_FLAG_OK_${_i})
    unset(CMAKE_REQUIRED_FLAGS)
    if(NOT RBDMK_FLAG_OK_${_i})
      message(FATAL_ERROR
        "RBDMK_PRODUCTION_BUILD: the locked flag '${_flag}' was REJECTED by "
        "${CMAKE_CXX_COMPILER} ${CMAKE_CXX_COMPILER_VERSION}.\n"
        "  The locked set is not negotiable per compile -- if a toolchain "
        "upgrade dropped this flag, re-derive the set (and every measured floor "
        "under it) rather than removing the flag here.")
    endif()
  endforeach()

  #===========================================================================
  # Requirement 1: apply the locked flags. Requirement 2: define the SVML macro
  # FROM CMAKE, not from the environment.
  #===========================================================================
  # A LATENT INCLUDE-ORDER SIDE EFFECT, DOCUMENTED BECAUSE IT IS SILENT.
  # This module is included BEFORE LAMMPS' own
  #     if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CXX_FLAGS) -> RelWithDebInfo
  # default, and the string(APPEND) below makes CMAKE_CXX_FLAGS non-empty. So if a
  # caller passes NEITHER -DCMAKE_BUILD_TYPE nor -DCMAKE_CXX_FLAGS, that default is
  # SUPPRESSED: the build gets no per-config flags and, notably, NO -DNDEBUG, with
  # no warning. Every shipping path passes Release explicitly
  # (build_production_icpx.sh does, and so does the owner's documented configure
  # line), so this has never fired -- but it is exactly the kind of quiet
  # difference that makes two "identical" builds not identical, so it is asserted
  # rather than trusted.
  if(NOT CMAKE_BUILD_TYPE AND NOT BUILD_IS_MULTI_CONFIG)
    message(FATAL_ERROR
      "RBDMK_PRODUCTION_BUILD=ON requires an explicit -D CMAKE_BUILD_TYPE "
      "(use Release).\n"
      "  This module appends to CMAKE_CXX_FLAGS before LAMMPS' own "
      "'default to RelWithDebInfo if neither build type nor flags are set' "
      "logic runs, so leaving the build type unset would SILENTLY produce a "
      "build with no per-config flags and no -DNDEBUG. Refusing rather than "
      "guessing, because the resulting binary would look like a production "
      "build and would not be one.")
  endif()

  set(RBDMK_PRODUCTION_CXX_FLAGS
      "${RBDMK_ICPX_OPT} ${RBDMK_ICPX_ARCH} ${RBDMK_ICPX_ZMM} ${RBDMK_ICPX_FPMODEL} ${RBDMK_ICPX_RECORD}")
  string(APPEND CMAKE_CXX_FLAGS " ${RBDMK_PRODUCTION_CXX_FLAGS}")
  add_compile_definitions(${RBDMK_ICPX_SVMLDEF})

  #===========================================================================
  # Requirement 2: the production configuration must be VISIBLE in the output.
  #===========================================================================
  message(STATUS "")
  message(STATUS "================ RBDMK PRODUCTION BUILD (icpx) ================")
  message(STATUS "  compiler path       : ${CMAKE_CXX_COMPILER}")
  message(STATUS "  compiler id/version : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
  message(STATUS "  optimization        : ${RBDMK_ICPX_OPT}")
  message(STATUS "  effective -march    : ${RBDMK_ICPX_ARCH}")
  message(STATUS "  effective -fp-model : ${RBDMK_ICPX_FPMODEL}")
  message(STATUS "  qopt-zmm-usage      : ${RBDMK_ICPX_ZMM}")
  message(STATUS "  ${RBDMK_ICPX_SVMLDEF}  : DEFINED (by CMake, not by the environment)")
  message(STATUS "  flag recording      : ${RBDMK_ICPX_RECORD} (the verifier reads the")
  message(STATUS "                        locked set back out of each object)")
  message(STATUS "  codegen verification: POST_BUILD, mandatory -- the build FAILS if")
  message(STATUS "                        the expected SVML/AVX-512 codegen is absent,")
  message(STATUS "                        if any locked flag was dropped or overridden,")
  message(STATUS "                        or if any rbdmk object is not icpx-emitted.")
  message(STATUS "                        It does NOT verify vector width, nor any")
  message(STATUS "                        translation unit outside rbdmk_*.cpp")
  message(STATUS "  flags are locked in : cmake/Modules/RBDMKProduction.cmake")
  message(STATUS "===============================================================")
  message(STATUS "")

  # enable_testing() HERE, at DIRECTORY scope, and not in the finalize function
  # below. Called from inside a function it appeared to work -- no error, no
  # warning -- and generated NO CTestTestfile.cmake at all, so
  # `ctest -R rbdmk_codegen` reported "No tests were found!!!" AND EXITED 0.
  # A verification gate that silently passes by not existing is the exact
  # failure mode this module was written against, and it was introduced by the
  # module. The wrapper script now also passes --no-tests=error, so the two
  # mistakes would have to happen together to hide again.
  enable_testing()

endif()

#=============================================================================
# rbdmk_production_finalize() -- call ONCE, AFTER the `lammps` target exists.
#=============================================================================
# Split out of the block above because the two halves need different points in
# the configure: the flags and the compiler check must run BEFORE any target is
# created, and the POST_BUILD hook must run AFTER. Folding them together and
# including the module late would silently drop add_compile_definitions() for
# every target already created -- i.e. all of them -- which is the exact
# "-DRBDMK_ENABLE_SVML never reached the translation unit" failure this module
# exists to prevent, introduced by the module itself.
function(rbdmk_production_finalize)
  if(NOT RBDMK_PRODUCTION_BUILD)
    #=========================================================================
    # Requirement 4: the non-production path stays open, and says what it is.
    #=========================================================================
    # Announced only when KSPACE is actually being configured, so an ordinary
    # LAMMPS user building unrelated packages is not told about RBDMK.
    if(PKG_KSPACE)
      message(STATUS
        "RBDMK: development/portability build (RBDMK_PRODUCTION_BUILD=OFF). "
        "GCC and icpx are both allowed here and NO production-performance claim "
        "may be made from this binary -- per the owner's icpx directive gcc is "
        "COMPILES-ONLY. For the production build add -D RBDMK_PRODUCTION_BUILD=ON "
        "with CXX=icpx (or OMPI_CXX=icpx mpicxx); the locked flags and the "
        "reasoning behind each of them live in "
        "cmake/Modules/RBDMKProduction.cmake.")
    endif()
    return()
  endif()

  #===========================================================================
  # Requirement 3: POST-BUILD codegen verification, mandatory.
  #===========================================================================
  # Attached to the `lammps` library target, not to `lmp`, because the verifier
  # reads the RBDMK OBJECT FILES (requirement 3's stated preference) and those
  # belong to that target. A plain `cmake --build build-icpx-prod -j` therefore
  # cannot produce an unverified "production" binary: the objects exist only
  # after this target builds, this command runs immediately afterwards, and a
  # non-zero exit fails the build.
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  set(_verifier "${LAMMPS_DIR}/tools/verify_rbdmk_codegen.py")
  if(NOT EXISTS "${_verifier}")
    message(FATAL_ERROR
      "RBDMK_PRODUCTION_BUILD: the codegen verifier is missing at ${_verifier}. "
      "A production build without it would be an unverified binary wearing the "
      "production label, which is exactly what this mode exists to prevent.")
  endif()
  add_custom_command(TARGET lammps POST_BUILD
    COMMAND ${Python3_EXECUTABLE} "${_verifier}"
            --build-dir "${CMAKE_BINARY_DIR}"
    COMMENT "RBDMK: verifying the production SVML/AVX-512 codegen from the object files"
    VERBATIM)

  #===========================================================================
  # Requirement 5: the same check, exposed as a test.
  #===========================================================================
  #     ctest --test-dir build-icpx-prod -R rbdmk_codegen
  # enable_testing() is called at directory scope above (calling it here, inside
  # a function, silently generated no CTestTestfile.cmake at all). It is called
  # by this module rather than left to LAMMPS' own ENABLE_TESTING option, which
  # pulls in the whole unit-test tree; a production build must be able to run
  # this one gate without that.
  add_test(NAME rbdmk_codegen
           COMMAND ${Python3_EXECUTABLE} "${_verifier}"
                   --build-dir "${CMAKE_BINARY_DIR}")
  set_tests_properties(rbdmk_codegen PROPERTIES LABELS "rbdmk;production")
endfunction()
