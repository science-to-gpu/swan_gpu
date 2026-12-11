# lane m1b-m1pos-integrate: unified M1-POS / M1-POS+ sources, strict host tables,
# compile-time mutant isolation (swg_m1pos_val[_prod]), nest_in, validation prod host, and m1pos tools.
# Included via a single line in CMakeLists.txt.

set(SWG_M1POS_CORE_SOURCES
  src/point/m1pos_case.cpp
  src/point/m1pos_exec_cpu.cpp
  src/point/m1pos_solve.cpp
  src/abi/m1pos_session.cpp)
if(SWG_CUDA)
  list(APPEND SWG_M1POS_CORE_SOURCES src/point/m1pos_exec_cuda.cu)
else()
  list(APPEND SWG_M1POS_CORE_SOURCES src/point/m1pos_exec_nocuda.cpp)
endif()

# Host frozen table builder and nest_in MUST keep -ffp-contract=off in BOTH strict and prod profiles.
set_source_files_properties(src/point/m1pos_case.cpp src/nest/nest_in.cpp
                            PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

# Enforce 0 register spills / 0 local-memory usage at compile time for optimized M1-POS CUDA kernels
# (Debug -O0 -g builds skip -Xptxas=-Werror so preset=debug + SWG_DEBUG_CHECKS=1 compiles cleanly).
if(SWG_CUDA)
  set_source_files_properties(src/point/m1pos_exec_cuda.cu
                              PROPERTIES COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Debug>>:-Xptxas=-warn-spills,-warn-lmem-usage,-Werror>")
endif()

# Add release (kMutants=false) M1-POS objects to swgcore (strict), swgcore_val (validation strict), and swgcore_prod (prod).
target_sources(swgcore PRIVATE ${SWG_M1POS_CORE_SOURCES})
if(TARGET swgcore_val)
  target_sources(swgcore_val PRIVATE ${SWG_M1POS_CORE_SOURCES})
endif()
if(TARGET swgcore_prod)
  target_sources(swgcore_prod PRIVATE ${SWG_M1POS_CORE_SOURCES})
endif()

# Add nest_in.cpp to swgnest and its variants (zero edits to src/nest/nest.cmake).
foreach(_nt swgnest swgnest_mut1 swgnest_mut2 swgnest_mut3 swgnest_mut4 swgnest_fault)
  if(TARGET ${_nt})
    target_sources(${_nt} PRIVATE src/nest/nest_in.cpp)
  endif()
endforeach()

# Validation-only mutant executors (SWG_M1POS_MUTANTS=1 -> kMutants=true, weak factories make_m1pos_exec_*_mut).
# Linked ONLY into val/libswg_host[_prod].so and m1pos validation tools; NEVER into release libswg_host[_prod].so!
set(SWG_M1POS_VAL_SOURCES src/point/m1pos_exec_cpu.cpp)
if(SWG_CUDA)
  list(APPEND SWG_M1POS_VAL_SOURCES src/point/m1pos_exec_cuda.cu)
endif()

add_library(swg_m1pos_val STATIC ${SWG_M1POS_VAL_SOURCES})
target_compile_definitions(swg_m1pos_val PRIVATE SWG_M1POS_MUTANTS=1)
target_compile_options(swg_m1pos_val PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                             $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS} -Xcompiler=-fvisibility=hidden>)
target_link_libraries(swg_m1pos_val PUBLIC swgcore)

if(TARGET swgcore_prod)
  add_library(swg_m1pos_val_prod STATIC ${SWG_M1POS_VAL_SOURCES})
  target_compile_definitions(swg_m1pos_val_prod PRIVATE SWG_M1POS_MUTANTS=1)
  target_compile_options(swg_m1pos_val_prod PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS_PROD}>
                                                    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS_PROD}>)
  target_link_libraries(swg_m1pos_val_prod PUBLIC swgcore_prod)
endif()

# Link validation mutant executors into validation DSOs ONLY (release swg_host / swg_host_prod never see them!)
target_link_libraries(swg_host_val PRIVATE -Wl,--whole-archive swg_m1pos_val -Wl,--no-whole-archive)
if(TARGET swg_host_prod_val AND TARGET swg_m1pos_val_prod)
  target_link_libraries(swg_host_prod_val PRIVATE -Wl,--whole-archive swg_m1pos_val_prod -Wl,--no-whole-archive)
endif()

# Validation hosted SWAN binary linked against val/libswg_host_prod.so (M1-POS prod V3 diagnostic).
# host/build_host.sh hard-codes -lswg_host, which resolves the STRICT val/libswg_host.so sitting next to the
# prod DSO (critic m1b-m1pos A1). tests/m1pos/build_host_prod.sh runs build_host.sh and then relinks the
# already-compiled objects with -lswg_host_prod (0 recompiles), asserting DT_NEEDED and the ldd-resolved DSO.
if(SWG_BUILD_HOST AND NOT SWG_SANITIZE AND TARGET swg_host_prod_val)
  file(GLOB SWG_M1POS_HOST_INPUTS ${CMAKE_SOURCE_DIR}/host/patches/*.patch ${CMAKE_SOURCE_DIR}/host/src/*.f90)
  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/val_prod/host/swangpu
    COMMAND ${CMAKE_SOURCE_DIR}/tests/m1pos/build_host_prod.sh ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}/val_prod/host $<TARGET_FILE:swg_host_prod_val>
    # swg_host_val: build_host.sh's bootstrap link step resolves -lswg_host = val/libswg_host.so (critic Pass 2: a
    # standalone `--target swangpu_val_prod` from a clean preset must build it first)
    DEPENDS swg_host_prod_val swg_host_val ${SWG_M1POS_HOST_INPUTS} ${CMAKE_SOURCE_DIR}/host/build_host.sh
            ${CMAKE_SOURCE_DIR}/tests/m1pos/build_host_prod.sh
    COMMENT "building hosted SWAN, prod validation variant (val_prod/host/swangpu -> libswg_host_prod.so)"
    VERBATIM)
  add_custom_target(swangpu_val_prod ALL DEPENDS ${CMAKE_BINARY_DIR}/val_prod/host/swangpu)
endif()

# swg-serve variants (critic m1b-m1pos A2): swg-serve (release strict, nest.cmake) and swg-serve_prod (release
# prod) have NO validation-hooks provider → load_m1pos admits gpu-validated rows only, whatever SWG_ADMIT says.
# swg-serve_val = the same release objects + src/abi/hooks_validation.cpp (validation target: SWG_ADMIT=implemented).
add_executable(swg-serve_val tools/swg-serve/main.cpp src/abi/hooks_validation.cpp)
target_compile_options(swg-serve_val PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(swg-serve_val PRIVATE swgnest)
set_target_properties(swg-serve_val PROPERTIES LINKER_LANGUAGE CXX)

if(TARGET swgcore_prod)
  add_library(swgnest_prod STATIC ${SWG_NEST_SOURCES} src/nest/nest_in.cpp)
  target_include_directories(swgnest_prod PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(swgnest_prod PUBLIC SWG_NEST_MUTANT=0)
  if(SWG_CUDA)
    set(_swg_nest_cuda_prod ${SWG_CUDA_FLAGS_PROD} $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-warn-spills,-warn-lmem-usage,-Werror>)
  else()
    set(_swg_nest_cuda_prod "")
  endif()
  target_compile_options(swgnest_prod PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS_PROD}>
                                              $<$<COMPILE_LANGUAGE:CUDA>:${_swg_nest_cuda_prod}>)
  target_link_libraries(swgnest_prod PUBLIC swgcore_prod)
  add_executable(swg-serve_prod tools/swg-serve/main.cpp)
  target_compile_options(swg-serve_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
  target_link_libraries(swg-serve_prod PRIVATE swgnest_prod)
  set_target_properties(swg-serve_prod PROPERTIES LINKER_LANGUAGE CXX)
endif()

# --- M1-POS verification & benchmark tools -------------------------------------------------------
# m1pos_admit / m1pos_admit_prod: link RELEASE swgcore / swgcore_prod only (no hooks, no mutant factories!)
add_executable(m1pos_admit tests/m1pos/m1pos_admit.cpp)
target_compile_options(m1pos_admit PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(m1pos_admit PRIVATE swgcore)
set_target_properties(m1pos_admit PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME m1pos_admit COMMAND m1pos_admit)

if(TARGET swgcore_prod)
  add_executable(m1pos_admit_prod tests/m1pos/m1pos_admit.cpp)
  target_compile_options(m1pos_admit_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
  target_link_libraries(m1pos_admit_prod PRIVATE swgcore_prod)
  set_target_properties(m1pos_admit_prod PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME m1pos_admit_prod COMMAND m1pos_admit_prod)
endif()

# m1pos_unit / m1pos_unit_prod: QTL2 OTF bitwise, ADDDIS strict/prod equivalence, PRECOR 5-override, nest_in
add_executable(m1pos_unit tests/m1pos/m1pos_unit.cpp)
target_compile_options(m1pos_unit PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(m1pos_unit PRIVATE swgnest swgcore)
set_target_properties(m1pos_unit PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME m1pos_unit COMMAND m1pos_unit)

if(TARGET swgcore_prod)
  add_executable(m1pos_unit_prod tests/m1pos/m1pos_unit.cpp src/nest/nest_bnd.cpp src/nest/nest_in.cpp)
  target_compile_options(m1pos_unit_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
  target_link_libraries(m1pos_unit_prod PRIVATE swgcore_prod)
  set_target_properties(m1pos_unit_prod PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME m1pos_unit_prod COMMAND m1pos_unit_prod)
endif()

# m1pos_lockstep / m1pos_lockstep_prod: V2 lockstep (free + resync, CPU orders & CUDA, Q2/Q3 canaries, mutants)
add_executable(m1pos_lockstep tests/m1pos/m1pos_lockstep.cpp)
target_compile_options(m1pos_lockstep PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(m1pos_lockstep PRIVATE -Wl,--whole-archive swg_m1pos_val -Wl,--no-whole-archive swgcore)
set_target_properties(m1pos_lockstep PROPERTIES LINKER_LANGUAGE CXX)

if(TARGET swgcore_prod AND TARGET swg_m1pos_val_prod)
  add_executable(m1pos_lockstep_prod tests/m1pos/m1pos_lockstep.cpp)
  target_compile_options(m1pos_lockstep_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
  target_link_libraries(m1pos_lockstep_prod PRIVATE -Wl,--whole-archive swg_m1pos_val_prod -Wl,--no-whole-archive swgcore_prod)
  set_target_properties(m1pos_lockstep_prod PROPERTIES LINKER_LANGUAGE CXX)
endif()

# m1pos_vram: R1 10^6-pt DCTA VRAM probe (36x32 & 36x31) + OTF QTL2 bitwise check
add_executable(m1pos_vram tests/m1pos/m1pos_vram.cpp)
target_compile_options(m1pos_vram PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(m1pos_vram PRIVATE swgcore)
set_target_properties(m1pos_vram PROPERTIES LINKER_LANGUAGE CXX)

# m1pos_bench / m1pos_bench_prod: P1 (B=1) & P2 (B=8 distinct forcings) locked paired timing harness
add_executable(m1pos_bench tests/m1pos/m1pos_bench.cpp)
target_compile_options(m1pos_bench PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(m1pos_bench PRIVATE swgcore)
set_target_properties(m1pos_bench PROPERTIES LINKER_LANGUAGE CXX)

if(TARGET swgcore_prod)
  add_executable(m1pos_bench_prod tests/m1pos/m1pos_bench.cpp)
  target_compile_options(m1pos_bench_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
  target_link_libraries(m1pos_bench_prod PRIVATE swgcore_prod)
  set_target_properties(m1pos_bench_prod PROPERTIES LINKER_LANGUAGE CXX)
endif()

# m1pos_speed_test / m1pos_speed_test_prod (lane m6-fullphys-speed): stored vs OTF QTL2, IQUAD=0,
# device INSAC/SWSTPC parity, multi-slot wet-NaN isolation, tight-budget fail-closed & OTF fallback.
add_executable(m1pos_speed_test tests/m1pos/m1pos_speed_test.cpp)
target_compile_options(m1pos_speed_test PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(m1pos_speed_test PRIVATE swgcore)
set_target_properties(m1pos_speed_test PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME m1pos_speed_test COMMAND m1pos_speed_test --backend cpu)

if(TARGET swgcore_prod)
  add_executable(m1pos_speed_test_prod tests/m1pos/m1pos_speed_test.cpp)
  target_compile_options(m1pos_speed_test_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
  target_link_libraries(m1pos_speed_test_prod PRIVATE swgcore_prod)
  set_target_properties(m1pos_speed_test_prod PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME m1pos_speed_test_prod COMMAND m1pos_speed_test_prod --backend cpu)
endif()

# m1pos_speed_a1 (lane m6-fullphys-speed r1): direct CudaExecutor unequal-occupancy (A1) regression test.
if(SWG_CUDA)
  add_executable(m1pos_speed_a1 tests/m1pos/m1pos_speed_a1.cu)
  target_compile_options(m1pos_speed_a1 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                                $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
  target_link_libraries(m1pos_speed_a1 PRIVATE swgcore)
  set_target_properties(m1pos_speed_a1 PROPERTIES LINKER_LANGUAGE CXX)
endif()

# ---- lane m2-post29-debt: tracked post-merge #28/#29 debt --------------------------------------------------------
# D1 (review m6-fullphys-speed): the unequal-occupancy split-kernel A1 guard runs under ctest (and so gate_fast), not
# only from gate_m6_fullphys_speed.sh.
if(SWG_CUDA)
  add_test(NAME m1pos_speed_a1 COMMAND m1pos_speed_a1)
  set_tests_properties(m1pos_speed_a1 PROPERTIES TIMEOUT 600)
endif()

# §6e release-negative (M1_PROMOTE_DECISION): the strict RELEASE gate of an architecture outside SWG_VALIDATED_CUDA_ARCHS.
# Same source as m1pos_admit with SWG_M1POS_ADMIT_UNVAL_ARCH=1: gate.cpp is compiled into the test with
# SWG_VALIDATED_CUDA_ARCHS_OK=0 (replacing swgcore's gate object), every gpu-validated row must be capped at
# gpu-implemented, refused at the release level and admitted at the validation level (SWG_ADMIT=implemented, CP2 P1).
add_executable(m1pos_admit_unval_arch tests/m1pos/m1pos_admit.cpp)
target_compile_definitions(m1pos_admit_unval_arch PRIVATE SWG_M1POS_ADMIT_UNVAL_ARCH=1)
target_compile_options(m1pos_admit_unval_arch PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(m1pos_admit_unval_arch PRIVATE swgcore)
set_target_properties(m1pos_admit_unval_arch PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME m1pos_admit_unval_arch COMMAND m1pos_admit_unval_arch)
set_tests_properties(m1pos_admit_unval_arch PROPERTIES PASS_REGULAR_EXPRESSION
                     "arch_scope: validated_cuda_archs_ok=0 fp_profile=strict cap=gpu-implemented rows_reached=34"
                     FAIL_REGULAR_EXPRESSION "FAIL:")

# B1 (review m6-fullphys-speed): M1PosSolver::materialize is [[nodiscard]]. A probe TU that discards the result must be
# diagnosed by the compiler (fail-first: without the attribute it compiles silently and this test fails).
set(_swg_nodiscard_probe ${CMAKE_BINARY_DIR}/swg_probe/m1pos_materialize_discard.cpp)
file(WRITE ${_swg_nodiscard_probe}
     "#include \"point/m1pos_solve.h\"\n"
     "void swg_probe_discard(const swg::M1PosSolver& s, const swg::real* c, float* cd) { s.materialize(0, c, 1, 1, cd); }\n")
add_test(NAME m1pos_materialize_nodiscard
         COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -fsyntax-only -Werror=unused-result -I${CMAKE_SOURCE_DIR}/src
                 ${_swg_nodiscard_probe})
set_tests_properties(m1pos_materialize_nodiscard PROPERTIES
                     PASS_REGULAR_EXPRESSION "ignoring return value of .*materialize.*nodiscard")

# §6d (M1_PROMOTE_DECISION): the release transport session object reads no environment variable at all (the
# SWG_BACKEND override lives in the validation hooks provider only). Fail-first: main's tsession.cpp.o calls getenv.
foreach(_swg_core swgcore swgcore_prod)
  if(TARGET ${_swg_core})
    add_test(NAME tsession_release_no_env_${_swg_core}
             COMMAND sh -c "o=\"$1\"; test -f \"$o\" || { echo \"missing $o\"; exit 2; }; if nm -uC \"$o\" | grep -q getenv; then echo \"FAIL: $o calls getenv\"; exit 1; fi; if strings -a \"$o\" | grep -q SWG_BACKEND; then echo \"FAIL: $o names SWG_BACKEND\"; exit 1; fi; echo \"ok: $o\""
                     sh ${CMAKE_BINARY_DIR}/CMakeFiles/${_swg_core}.dir/src/abi/tsession.cpp.o)
  endif()
endforeach()
