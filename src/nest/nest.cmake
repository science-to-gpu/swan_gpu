# lane m1b-canairy-serve: parent → nest boundary handoff (src/nest), swg-serve, tests/nest.
# Included from the top-level CMakeLists.txt (one line). Mutant variants (SWG_NEST_MUTANT=1..4) are
# EXCLUDE_FROM_ALL targets built only by scripts/gate_m1b_nest.sh, as is the fault-injection test build
# swg-serve_fault (SWG_NEST_FAULT=1: op fault_arm makes the n-th device allocation fail; never in swg-serve).
set(SWG_NEST_SOURCES src/nest/nest_bnd.cpp src/nest/nest_handoff.cpp src/nest/json.cpp src/nest/serve.cpp src/nest/confined_fs.cpp
                      src/nest/p4_batch.cpp)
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
swg_nest_exe(test_nest_unit tests/nest/test_nest_unit.cpp swgnest)
add_test(NAME nest_unit COMMAND test_nest_unit)
# lane m2-p4-operational: host helpers of the operational P4 batch (MAT-5, batch capsule identity, tiles, ROI names)
swg_nest_exe(test_p4_batch tests/nest/test_p4_batch.cpp swgnest)
add_test(NAME p4_batch_unit COMMAND test_p4_batch)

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
