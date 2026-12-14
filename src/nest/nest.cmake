# lane m1b-canairy-serve: parent → nest boundary handoff (src/nest), swg-serve, tests/nest.
# Included from the top-level CMakeLists.txt (one line). Mutant variants (SWG_NEST_MUTANT=1..4) are
# EXCLUDE_FROM_ALL targets built only by scripts/gate_m1b_nest.sh, as is the fault-injection test build
# swg-serve_fault (SWG_NEST_FAULT=1: op fault_arm makes the n-th device allocation fail; never in swg-serve).
set(SWG_NEST_SOURCES src/nest/nest_bnd.cpp src/nest/nest_handoff.cpp src/nest/json.cpp src/nest/serve.cpp src/nest/confined_fs.cpp
                      src/nest/p4_batch.cpp src/nest/stage21_batch.cpp)
# Stage-21 depth/boundary math must keep -ffp-contract=off in BOTH strict and prod profiles.
set_source_files_properties(src/nest/stage21_batch.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
if(SWG_CUDA)
  list(APPEND SWG_NEST_SOURCES src/nest/nest_cuda.cu)
  # spills / local memory in the extractor are build errors (gate: 0 spills)
  set(SWG_NEST_CUDA_FLAGS ${SWG_CUDA_FLAGS} -Xptxas=-warn-spills,-warn-lmem-usage,-Werror)
else()
  list(APPEND SWG_NEST_SOURCES src/nest/nest_nocuda.cpp)
  set(SWG_NEST_CUDA_FLAGS "")
endif()

function(swg_nest_library name mutant)
  add_library(${name} STATIC ${SWG_NEST_SOURCES})
  target_include_directories(${name} PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(${name} PUBLIC SWG_NEST_MUTANT=${mutant} ${ARGN})
  target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                         $<$<COMPILE_LANGUAGE:CUDA>:${SWG_NEST_CUDA_FLAGS}>)
  target_link_libraries(${name} PUBLIC swgcore swgroi)  # swgroi: run_p4 ROI outputs (lane m2-p4-operational)
endfunction()

function(swg_nest_exe name src lib)
  add_executable(${name} ${src})
  target_compile_options(${name} PRIVATE ${SWG_CXX_FLAGS})
  target_link_libraries(${name} PRIVATE ${lib})
  set_target_properties(${name} PROPERTIES LINKER_LANGUAGE CXX)
endfunction()

swg_nest_library(swgnest 0)
swg_nest_exe(swg-serve tools/swg-serve/main.cpp swgnest)
swg_nest_exe(nest_oracle tests/nest/nest_oracle.cpp swgnest)
swg_nest_exe(test_nest_specout tests/nest/test_nest_specout.cpp swgnest)
swg_nest_exe(test_nest_unit tests/nest/test_nest_unit.cpp swgnest)
add_test(NAME nest_unit COMMAND test_nest_unit)
# lane m2-p4-operational: host helpers of the operational P4 batch (MAT-5, batch capsule identity, tiles, ROI names)
swg_nest_exe(test_p4_batch tests/nest/test_p4_batch.cpp swgnest)
add_test(NAME p4_batch_unit COMMAND test_p4_batch)
# lane m2-stage21-serve: Stage-21 multi-hour persistent runner unit tests (wlev, wind, bnd, tiles, serve ops)
swg_nest_exe(test_stage21_batch tests/nest/test_stage21_batch.cpp swgnest)
add_test(NAME stage21_batch_unit COMMAND test_stage21_batch)

# swgnest_prod (cmake/m1pos_targets.cmake, included later) compiles SWG_NEST_SOURCES too: it needs swgroi for run_p4.
# Deferred to the end of the top-level directory so this file stays the only one that changes.
function(swg_nest_link_roi_deferred)
  if(TARGET swgnest_prod)
    target_link_libraries(swgnest_prod PUBLIC swgroi)
  endif()
endfunction()
cmake_language(DEFER CALL swg_nest_link_roi_deferred)

foreach(k 1 2 3 4)
  swg_nest_library(swgnest_mut${k} ${k})
  swg_nest_exe(nest_oracle_mut${k} tests/nest/nest_oracle.cpp swgnest_mut${k})
  swg_nest_exe(swg-serve_mut${k} tools/swg-serve/main.cpp swgnest_mut${k})
  set_target_properties(swgnest_mut${k} nest_oracle_mut${k} swg-serve_mut${k} PROPERTIES EXCLUDE_FROM_ALL TRUE)
endforeach()

swg_nest_library(swgnest_fault 0 SWG_NEST_FAULT=1)
swg_nest_exe(swg-serve_fault tools/swg-serve/main.cpp swgnest_fault)
set_target_properties(swgnest_fault swg-serve_fault PROPERTIES EXCLUDE_FROM_ALL TRUE)

# lane m2-stage21-serve: validation-only Stage-21 mutants (1=stale_wlev, 2=stale_wind, 3=stale_bnd).
# EXCLUDE_FROM_ALL and NEVER compiled into release swg-serve / swg-serve_prod.
set(_s21_mut_names wlev wind bnd)
foreach(_s21_idx 1 2 3)
  math(EXPR _s21_zero "${_s21_idx} - 1")
  list(GET _s21_mut_names ${_s21_zero} _s21_nm)
  add_library(swgnest_s21_mut_${_s21_nm} STATIC ${SWG_NEST_SOURCES} src/nest/nest_in.cpp)
  target_include_directories(swgnest_s21_mut_${_s21_nm} PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(swgnest_s21_mut_${_s21_nm} PUBLIC SWG_NEST_MUTANT=0 SWG_STAGE21_MUTANT=${_s21_idx})
  target_compile_options(swgnest_s21_mut_${_s21_nm} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                                            $<$<COMPILE_LANGUAGE:CUDA>:${SWG_NEST_CUDA_FLAGS}>)
  target_link_libraries(swgnest_s21_mut_${_s21_nm} PUBLIC swgcore swgroi)
  add_executable(swg-serve_s21_mut_${_s21_nm} tools/swg-serve/main.cpp src/abi/hooks_validation.cpp)
  target_compile_options(swg-serve_s21_mut_${_s21_nm} PRIVATE ${SWG_CXX_FLAGS})
  target_link_libraries(swg-serve_s21_mut_${_s21_nm} PRIVATE swgnest_s21_mut_${_s21_nm})
  set_target_properties(swg-serve_s21_mut_${_s21_nm} PROPERTIES LINKER_LANGUAGE CXX)
  set_target_properties(swgnest_s21_mut_${_s21_nm} swg-serve_s21_mut_${_s21_nm} PROPERTIES EXCLUDE_FROM_ALL TRUE)
endforeach()
# lane stage21-fast-rebind (D-S21-SPEED): fast rebind vs build_m1pos_tables bit-exactness (synthetic part in CTest;
# capsule part: test_stage21_fast_rebind --kit <staged gate kit> [--bench N])
swg_nest_exe(test_stage21_fast_rebind tests/nest/test_stage21_fast_rebind.cpp swgnest)
add_test(NAME stage21_fast_rebind_unit COMMAND test_stage21_fast_rebind)
