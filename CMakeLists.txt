# SWAN_GPU — libswg core, tools, tests and the hosted SWAN binary `swangpu` (lane m0-core).
# Use scripts/build.sh <preset>; presets are in CMakePresets.json.
cmake_minimum_required(VERSION 3.24)
project(swan_gpu LANGUAGES CXX)

option(SWG_CUDA "build the cuda backend (native code for one architecture, no PTX)" OFF)
set(SWG_CUDA_ARCH "$ENV{SWG_CUDA_ARCH}" CACHE STRING "compute capability of the target GPU, e.g. 61 (GTX 1080 Ti) or 120 (RTX 5090); from scripts/host.sh")
option(SWG_SANITIZE "AddressSanitizer + UndefinedBehaviorSanitizer (cpu backend only)" OFF)
option(SWG_DEBUG_CHECKS "debug mode: NaN-filled slots, canaries, forced sync after each launch" OFF)
option(SWG_BUILD_HOST "build the hosted SWAN binary swangpu from external/ + host/patches" ON)
option(SWG_BUILD_ADJOINT "build GPU-native differentiable SWAN libswg_adjoint.so (ADR-0009, Release FP32)" ON)
set(SWG_PRESET_NAME "custom" CACHE STRING "preset name recorded in artifacts")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

execute_process(COMMAND git -C ${CMAKE_SOURCE_DIR} rev-parse --short=12 HEAD
                OUTPUT_VARIABLE SWG_GIT_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git -C ${CMAKE_SOURCE_DIR} status --porcelain --untracked-files=no
                OUTPUT_VARIABLE SWG_GIT_DIRTY OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT SWG_GIT_COMMIT)
  set(SWG_GIT_COMMIT "nogit")
endif()
if(SWG_GIT_DIRTY)
  string(APPEND SWG_GIT_COMMIT "+dirty")
endif()

# Strict floating point first (design §2): no contraction to FMA, no fast-math, denormals kept.
# Warnings are errors.
set(SWG_CXX_FLAGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror
                  -ffp-contract=off -fno-fast-math -fvisibility=hidden)
# exact reference identity (cmake/oracle_pin.txt) → capsule meta.reference
foreach(key tarball_sha256 exe_sha256 flags compiler)
  file(STRINGS ${CMAKE_SOURCE_DIR}/cmake/oracle_pin.txt pin_line REGEX "^${key}: ")
  string(REGEX REPLACE "^${key}: " "" SWG_PIN_${key} "${pin_line}")
  if(SWG_PIN_${key} STREQUAL "")
    message(FATAL_ERROR "cmake/oracle_pin.txt: missing '${key}'")
  endif()
endforeach()
set(SWG_DEFS SWG_BUILD_ID="${SWG_GIT_COMMIT}" SWG_BUILD_PRESET="${SWG_PRESET_NAME}"
    SWG_ORACLE_TARBALL_SHA256="${SWG_PIN_tarball_sha256}" SWG_ORACLE_EXE_SHA256="${SWG_PIN_exe_sha256}"
    SWG_ORACLE_BUILD="${SWG_PIN_compiler} ${SWG_PIN_flags}")
if(SWG_DEBUG_CHECKS)
  list(APPEND SWG_DEFS SWG_DEBUG_CHECKS=1)
endif()
if(SWG_SANITIZE)
  if(SWG_CUDA)
    message(FATAL_ERROR "SWG_SANITIZE is for the cpu backend only")
  endif()
  set(SWG_SAN_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
endif()

set(SWG_SOURCES
  src/capsule/capsule.cpp
  src/abi/abi.cpp
  src/abi/gate.cpp
  src/sched/sched.cpp
  src/sched/unstruct_dag.cpp  # lane m4-unstruct-dag (ADR-0007)
  src/core/arena.cpp
  src/core/case_data.cpp
  src/abi/tsession.cpp
  src/point/tcase.cpp
  src/point/swgsp.cpp
  src/point/treplay.cpp
  src/point/texec_cpu.cpp
  src/point/tsolve.cpp
  src/point/tlockstep.cpp
  src/backend/backend_cpu.cpp
  src/backend/probe_run.cpp)
# lane m1a-exec: executors, conflict DAG, cost-model probe problems (list kept in its own file)
include(${CMAKE_SOURCE_DIR}/src/backend/exec_sources.cmake)

if(SWG_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  # Targets link with the C++ toolchain. The implicit link line nvcc reports belongs to its host
  # compiler (the conda sysroot) and must not leak into the system link; cudart is linked explicitly.
  set(CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES "")
  set(CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES "")
  set(CMAKE_CUDA_RUNTIME_LIBRARY None)
  list(APPEND SWG_SOURCES src/backend/backend_cuda.cu)
  list(APPEND SWG_SOURCES src/point/texec_cuda.cu)
  list(APPEND SWG_DEFS SWG_HAVE_CUDA=1)
  # nvcc cannot parse a recent system glibc <math.h> (rsqrt/rsqrtf exception specifications clash with
  # CUDA's math_functions.h): CMAKE_CUDA_HOST_COMPILER must be a g++ with the conda sysroot — the presets
  # take it from $CUDAHOSTCXX (scripts/host.sh). C++ sources still build with CMAKE_CXX_COMPILER.
  # native code for ONE architecture only: no PTX in the objects, nothing compiled at run time (gate S1)
  if(NOT SWG_CUDA_ARCH MATCHES "^[0-9]+$")
    message(FATAL_ERROR "SWG_CUDA_ARCH is not set (source scripts/host.sh or pass -DSWG_CUDA_ARCH=61)")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${SWG_CUDA_ARCH}-real")
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # strict: no FMA contraction on the device either
  set(SWG_CUDA_FLAGS --fmad=false -Werror all-warnings -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off)
else()
  list(APPEND SWG_SOURCES src/backend/backend_nocuda.cpp)
endif()

# Validated CUDA architecture scope (M1_PROMOTE_DECISION §6e + §8, lanes m2-post29-debt / sm120-v2-promote): the strict
# gpu-validated evidence is sm_61 + sm_120 (features.yaml validated_scope.arch; sm_120 promoted for v2.0.0).
# SWG_VALIDATED_CUDA_ARCHS_OK = 1 iff this is a cpu build or EVERY entry of CMAKE_CUDA_ARCHITECTURES (suffix -real /
# -virtual stripped) is listed in SWG_VALIDATED_CUDA_ARCHS; otherwise 0 and
# src/abi/gate.cpp caps every gpu-validated row at gpu-implemented (as for prod). Extending the list is a manager DECISION.
set(SWG_VALIDATED_CUDA_ARCHS "61;120" CACHE STRING "CUDA architectures (CMake list) whose strict gpu-validated evidence is ratified")
set(SWG_VALIDATED_CUDA_ARCHS_OK 1)
if(SWG_CUDA)
  foreach(_swg_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-(real|virtual)$" "" _swg_arch_num "${_swg_arch}")
    if(NOT _swg_arch_num IN_LIST SWG_VALIDATED_CUDA_ARCHS)
      set(SWG_VALIDATED_CUDA_ARCHS_OK 0)
    endif()
  endforeach()
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(SWG_VALIDATED_CUDA_ARCHS_OK 0)
  endif()
endif()
set(SWG_VALIDATED_CUDA_ARCHS_OK ${SWG_VALIDATED_CUDA_ARCHS_OK} CACHE INTERNAL "1 = every CUDA arch of this build is validated (gate.cpp kValidatedCap)" FORCE)
message(STATUS "SWG_VALIDATED_CUDA_ARCHS=${SWG_VALIDATED_CUDA_ARCHS} CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} -> SWG_VALIDATED_CUDA_ARCHS_OK=${SWG_VALIDATED_CUDA_ARCHS_OK}")
list(APPEND SWG_DEFS SWG_VALIDATED_CUDA_ARCHS_OK=${SWG_VALIDATED_CUDA_ARCHS_OK})

include(${CMAKE_SOURCE_DIR}/cmake/coastal_sources.cmake)  # lane m1b-coastal-core
add_library(swgcore STATIC ${SWG_SOURCES})
target_include_directories(swgcore PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(swgcore PUBLIC ${SWG_DEFS})
target_compile_options(swgcore PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                       $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
if(SWG_SANITIZE)
  target_compile_options(swgcore PUBLIC ${SWG_SAN_FLAGS})
  target_link_options(swgcore PUBLIC ${SWG_SAN_FLAGS})
endif()
if(SWG_CUDA)
  target_link_libraries(swgcore PUBLIC CUDA::cudart)
endif()

# Validation-only core with SWG_VALIDATION_MUTANTS=1 (NEVER linked into shipped release DSOs or swg-replay!).
add_library(swgcore_val STATIC ${SWG_SOURCES})
target_include_directories(swgcore_val PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(swgcore_val PUBLIC ${SWG_DEFS} SWG_VALIDATION_MUTANTS=1)
target_compile_options(swgcore_val PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                           $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
if(SWG_SANITIZE)
  target_compile_options(swgcore_val PUBLIC ${SWG_SAN_FLAGS})
  target_link_options(swgcore_val PUBLIC ${SWG_SAN_FLAGS})
endif()
if(SWG_CUDA)
  target_link_libraries(swgcore_val PUBLIC CUDA::cudart)
endif()

# Shared library for the Fortran host: only the C ABI is exported and the C++ runtime is linked
# statically, so the conda gfortran link of SWAN needs nothing from the system C++ toolchain.
add_library(swg_host SHARED src/abi/host_exports.cpp)
target_compile_options(swg_host PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(swg_host PRIVATE -Wl,--whole-archive swgcore -Wl,--no-whole-archive)
target_link_options(swg_host PRIVATE -Wl,--version-script=${CMAKE_SOURCE_DIR}/src/abi/swg.map -Wl,--no-undefined)
if(NOT SWG_SANITIZE)
  target_link_options(swg_host PRIVATE -static-libstdc++ -static-libgcc)
endif()
set_target_properties(swg_host PROPERTIES LINK_DEPENDS ${CMAKE_SOURCE_DIR}/src/abi/swg.map)

set_target_properties(swg_host PROPERTIES LINKER_LANGUAGE CXX)

# Validation variant of the host library (ADR-0002 row 2): the SAME production objects (swgcore) plus
# the validation hooks object src/abi/hooks_validation.cpp — the only code that reads SWG_ADMIT,
# SWG_M1A_*, SWG_BRIDGE*, SWG_TEST_SEAM. Same file name in build/<preset>/val, so the same Fortran host links it there.
# The release library above (and host/swangpu) does not contain that object.
add_library(swg_host_val SHARED src/abi/host_exports.cpp src/abi/hooks_validation.cpp)
target_compile_definitions(swg_host_val PRIVATE SWG_VALIDATION_MUTANTS=1)
target_compile_options(swg_host_val PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(swg_host_val PRIVATE -Wl,--whole-archive swgcore_val -Wl,--no-whole-archive)
target_link_options(swg_host_val PRIVATE -Wl,--version-script=${CMAKE_SOURCE_DIR}/src/abi/swg.map -Wl,--no-undefined)
if(NOT SWG_SANITIZE)
  target_link_options(swg_host_val PRIVATE -static-libstdc++ -static-libgcc)
endif()
set_target_properties(swg_host_val PROPERTIES LINK_DEPENDS ${CMAKE_SOURCE_DIR}/src/abi/swg.map LINKER_LANGUAGE CXX
                      OUTPUT_NAME swg_host LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/val)

add_executable(swg-replay tools/swg-replay/main.cpp)
set_target_properties(swg-replay PROPERTIES LINKER_LANGUAGE CXX)
target_compile_options(swg-replay PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(swg-replay PRIVATE swgcore)

enable_testing()
foreach(t capsule sched arena abi probe)
  add_executable(test_${t} tests/core/test_${t}.cpp)
  if(t STREQUAL "abi")
    # the seam test (SWG_TEST_SEAM) is a validation hook: this test links the hooks provider (abi/hooks.h)
    target_sources(test_${t} PRIVATE src/abi/hooks_validation.cpp)
  endif()
  target_compile_options(test_${t} PRIVATE ${SWG_CXX_FLAGS})
  target_link_libraries(test_${t} PRIVATE swgcore)
  set_target_properties(test_${t} PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME ${t} COMMAND test_${t})
endforeach()

# lane m1a-transport: oracle-fixture tools (run by scripts/gate_m1a_transport.sh, not by ctest:
# the fixtures live under $SWG_DATA and are built by tests/m1a/mkfixtures.sh)
foreach(t m1a_points m1a_lockstep)
  add_executable(${t} tests/m1a/${t}.cpp)
  target_compile_definitions(${t} PRIVATE SWG_VALIDATION_MUTANTS=1)
  target_compile_options(${t} PRIVATE ${SWG_CXX_FLAGS})
  target_link_libraries(${t} PRIVATE swgcore_val)
  set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CXX)
endforeach()
foreach(t m1a_batch m1a_admit)
  add_executable(${t} tests/m1a/${t}.cpp)
  target_compile_options(${t} PRIVATE ${SWG_CXX_FLAGS})
  target_link_libraries(${t} PRIVATE swgcore)
  set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CXX)
endforeach()
# C ABI with several handles: validation binary (validation core + hooks object) and the same test
# against the shipped mutant-free release core alone (hook variables & mutants must change nothing there)
add_executable(m1a_abi tests/m1a/m1a_abi.cpp src/abi/hooks_validation.cpp)
target_compile_definitions(m1a_abi PRIVATE SWG_VALIDATION_MUTANTS=1)
target_compile_options(m1a_abi PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(m1a_abi PRIVATE swgcore_val)
set_target_properties(m1a_abi PROPERTIES LINKER_LANGUAGE CXX)

add_executable(m1a_abi_release tests/m1a/m1a_abi.cpp)
target_compile_options(m1a_abi_release PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(m1a_abi_release PRIVATE swgcore)
set_target_properties(m1a_abi_release PROPERTIES LINKER_LANGUAGE CXX)

add_subdirectory(tests/math)
add_subdirectory(tests/qcm)  # lane stage2-qcm-gen4 (M-S2D)
add_subdirectory(tests/exec)  # lane m1a-exec
add_subdirectory(tests/xnl)   # lane stage2-xnl-exact (M-S2C)
# lane m4-unstruct-dag (ADR-0007): OPTG=5 sweep DAG proof on synthetic meshes and the committed fixture meshes
add_executable(test_unstruct_dag tests/exec/test_unstruct_dag.cpp)
target_compile_options(test_unstruct_dag PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_unstruct_dag PRIVATE swgcore)
set_target_properties(test_unstruct_dag PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME unstruct_dag COMMAND test_unstruct_dag
         ${CMAKE_SOURCE_DIR}/tests/cases/m4_unstruct_prop
         ${CMAKE_SOURCE_DIR}/tests/cases/m4_unstruct_coastal
         ${CMAKE_SOURCE_DIR}/tests/cases/m4_unstruct_fullphys)
include(${CMAKE_SOURCE_DIR}/cmake/tmpl_targets.cmake)  # lane m1a-tmpl
include(${CMAKE_SOURCE_DIR}/cmake/coastal_targets.cmake)  # lane m1b-coastal-core
include(${CMAKE_SOURCE_DIR}/tests/m1b_windcap/windcap.cmake)  # lane m1b-wind-cap-sph
include(${CMAKE_SOURCE_DIR}/tests/m1b_nl/targets.cmake)  # lane m1b-nl-triad
include(${CMAKE_SOURCE_DIR}/src/roi/roi.cmake)  # lane m2-roi-extract
include(${CMAKE_SOURCE_DIR}/src/nest/nest.cmake)  # lane m1b-canairy-serve
include(${CMAKE_SOURCE_DIR}/src/batch/batch.cmake)  # lane m2-inverse-engine
include(${CMAKE_SOURCE_DIR}/cmake/m1pos_targets.cmake)  # lane m1b-m1pos-integrate
include(${CMAKE_SOURCE_DIR}/cmake/speed_targets.cmake)  # lane m1a-speed
include(${CMAKE_SOURCE_DIR}/src/unstruct/unstruct.cmake)  # lane stage2-unstruct-exec
include(${CMAKE_SOURCE_DIR}/src/s2/s2.cmake)  # lane stage2-s2-structured

# ADR-0008 Unified 2-Ring XNL/WRT Adapter (lane xnl-crown-integrate):
#   - Single-TU release CUDA instantiation (kMutants=false ONLY, --fmad=false, 0 spills) in swgcore / swgcore_val / swgcore_prod
#   - Validation-only mutant hook (kMutants=true, weak xnl_2ring_cuda_launch_val_impl) in swg_xnl_val -> validation targets ONLY!
if(SWG_CUDA)
  add_library(swg_xnl_2ring_core OBJECT ${CMAKE_SOURCE_DIR}/src/phys/xnl/xnl_2ring_adapter_cuda.cu)
  target_include_directories(swg_xnl_2ring_core PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(swg_xnl_2ring_core PRIVATE ${SWG_DEFS})
  target_compile_options(swg_xnl_2ring_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS} -Wno-deprecated-gpu-targets $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-warn-spills,-warn-lmem-usage,-Werror> -Xcompiler=-fvisibility=hidden>)
  target_link_libraries(swg_xnl_2ring_core PRIVATE CUDA::cudart)
  set(SWG_XNL_2RING_CORE_SOURCE $<TARGET_OBJECTS:swg_xnl_2ring_core>)
  add_library(swg_xnl_val STATIC ${CMAKE_SOURCE_DIR}/src/phys/xnl/xnl_2ring_adapter_val_cuda.cu)
  target_include_directories(swg_xnl_val PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(swg_xnl_val PUBLIC ${SWG_DEFS})
  target_compile_options(swg_xnl_val PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS} -Wno-deprecated-gpu-targets $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-warn-spills,-warn-lmem-usage,-Werror> -Xcompiler=-fvisibility=hidden>)
  target_link_libraries(swg_xnl_val PUBLIC CUDA::cudart)
  set_target_properties(swg_xnl_val PROPERTIES LINKER_LANGUAGE CXX)
  foreach(_xval_t swg_host_val swg_host_prod_val test_s2_exec_val m1pos_lockstep m1pos_lockstep_prod)
    if(TARGET ${_xval_t})
      target_link_libraries(${_xval_t} PRIVATE -Wl,--whole-archive swg_xnl_val -Wl,--no-whole-archive)
    endif()
  endforeach()
else()
  set(SWG_XNL_2RING_CORE_SOURCE ${CMAKE_SOURCE_DIR}/src/phys/xnl/xnl_2ring_adapter_nocuda.cpp)
endif()
target_sources(swgcore PRIVATE ${SWG_XNL_2RING_CORE_SOURCE})
if(TARGET swgcore_val)
  target_sources(swgcore_val PRIVATE ${SWG_XNL_2RING_CORE_SOURCE})
endif()
if(TARGET swgcore_prod)
  target_sources(swgcore_prod PRIVATE ${SWG_XNL_2RING_CORE_SOURCE})
endif()

add_subdirectory(tests/xnl_hoist)  # ADR-0008 hoisted S2 + M1-POS kSmemMemnl4 integration tests
add_subdirectory(tests/xnl_fast)   # ADR-0008 Mode-2 Fast XNL benchmarks & verification tests

# lane stage2-host-abi-wire (M-S2W2): wire OPTG=5 UnstructSession + src/unstruct/ into swgcore/swgcore_val/swgcore_prod
# (and thus libswg_host*.so). Host table builders keep -ffp-contract=off in both strict and prod profiles; release DSOs
# compile with SWG_UNSTRUCT_MUTANTS=0 and 0 spills (-Xptxas=-warn-spills,-warn-lmem-usage,-Werror).
set(SWG_UNSTRUCT_HOST_SOURCES
  src/abi/unstruct_session.cpp
  src/point/nl_tables.cpp
  ${SWG_UNSTRUCT_SOURCES})
set_source_files_properties(src/unstruct/unstruct_case.cpp src/point/nl_tables.cpp
                            PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
if(SWG_CUDA)
  set_source_files_properties(src/unstruct/unstruct_exec_cuda.cu
                              PROPERTIES COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Debug>>:-Xptxas=-warn-spills,-warn-lmem-usage,-Werror>")
endif()
target_sources(swgcore PRIVATE ${SWG_UNSTRUCT_HOST_SOURCES})
if(TARGET swgcore_val)
  target_sources(swgcore_val PRIVATE ${SWG_UNSTRUCT_HOST_SOURCES})
endif()
if(TARGET swgcore_prod)
  target_sources(swgcore_prod PRIVATE ${SWG_UNSTRUCT_HOST_SOURCES})
endif()

# ADR-0002 row 1: cross-slice single-live-solve (SWG_ERR_BUSY) unit test across {unstruct, transport, m1pos}
if(TARGET swgcore_val)
  add_executable(test_unstruct_busy tests/unstruct/test_unstruct_busy.cpp src/abi/hooks_validation.cpp)
  target_compile_options(test_unstruct_busy PRIVATE ${SWG_CXX_FLAGS})
  target_link_libraries(test_unstruct_busy PRIVATE swgcore_val)
  set_target_properties(test_unstruct_busy PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME unstruct_busy COMMAND test_unstruct_busy)
endif()

if(SWG_BUILD_HOST AND NOT SWG_SANITIZE)
  # Fortran host: fresh copy of the pristine source + host/patches + host/src, built by SWAN's own
  # Makefile with the oracle's flags (host/build_host.sh attests the compile lines).
  file(GLOB SWG_HOST_INPUTS ${CMAKE_SOURCE_DIR}/host/patches/*.patch ${CMAKE_SOURCE_DIR}/host/src/*.f90)
  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/host/swangpu
    COMMAND ${CMAKE_SOURCE_DIR}/host/build_host.sh ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}/host $<TARGET_FILE:swg_host>
    DEPENDS swg_host ${SWG_HOST_INPUTS} ${CMAKE_SOURCE_DIR}/host/build_host.sh
    COMMENT "building hosted SWAN (swangpu)"
    VERBATIM)
  add_custom_target(swangpu ALL DEPENDS ${CMAKE_BINARY_DIR}/host/swangpu)
  # validation host: the same Fortran sources and flags, linked with build/<preset>/val/libswg_host.so
  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/val/host/swangpu
    COMMAND ${CMAKE_SOURCE_DIR}/host/build_host.sh ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}/val/host $<TARGET_FILE:swg_host_val>
    DEPENDS swg_host_val ${SWG_HOST_INPUTS} ${CMAKE_SOURCE_DIR}/host/build_host.sh
    COMMENT "building hosted SWAN, validation variant (val/host/swangpu)"
    VERBATIM)
  add_custom_target(swangpu_val ALL DEPENDS ${CMAKE_BINARY_DIR}/val/host/swangpu)
endif()

# GPU-native differentiable SWAN (ADR-0009, libswg_adjoint.so): built by default in Release FP32 as a separate library.
# Guarded after all forward targets so SWG_CUDA_FLAGS, SWG_DEFS, swgcore, and forward cubins are untouched.
if(SWG_BUILD_ADJOINT)
  if(CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT SWG_REAL64 AND NOT SWG_SANITIZE)
    if(NOT COMMAND swg_adj_library)
      include(${CMAKE_SOURCE_DIR}/src/adjoint/adjoint.cmake)
    endif()
    function(_swg_enable_adjoint_default)
      if(TARGET swg_adjoint)
        set_target_properties(swg_adjoint PROPERTIES EXCLUDE_FROM_ALL FALSE)
      endif()
    endfunction()
    cmake_language(DEFER CALL _swg_enable_adjoint_default)
  else()
    message(STATUS "SWG_BUILD_ADJOINT=ON skipped: requires CMAKE_BUILD_TYPE=Release, FP32 (NOT SWG_REAL64), and NOT SWG_SANITIZE (got CMAKE_BUILD_TYPE='${CMAKE_BUILD_TYPE}', SWG_REAL64='${SWG_REAL64}', SWG_SANITIZE='${SWG_SANITIZE}')")
  endif()
endif()
