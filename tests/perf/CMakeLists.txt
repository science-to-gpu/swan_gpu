# lane m1a-speed: performance benchmark harness (strict + prod, EmptyPointFn + Haringvliet + Canairy
# geometry) and targeted unit/mutant verification suite (B1, B2, B3, B4, SMEM fallback, SINTGRL
# reorder, device INSAC/SWSTPC).

add_executable(bench_speed bench_speed.cpp)
target_compile_options(bench_speed PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(bench_speed PRIVATE swgcore)
set_target_properties(bench_speed PROPERTIES LINKER_LANGUAGE CXX)

add_executable(bench_speed_prod bench_speed.cpp)
target_compile_definitions(bench_speed_prod PRIVATE ${SWG_DEFS_PROD})
target_compile_options(bench_speed_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
target_link_libraries(bench_speed_prod PRIVATE swgcore_prod)
set_target_properties(bench_speed_prod PROPERTIES LINKER_LANGUAGE CXX)

# Standalone dlopen real-DSO benchmark (ZERO swgcore objects linked!)
add_executable(bench_dso bench_dso.cpp ${CMAKE_SOURCE_DIR}/src/capsule/capsule.cpp)
target_include_directories(bench_dso PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(bench_dso PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(bench_dso PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(bench_dso PROPERTIES LINKER_LANGUAGE CXX)

add_executable(test_speed_unit test_speed_unit.cpp)
target_compile_definitions(test_speed_unit PRIVATE SWG_VALIDATION_MUTANTS=1)
target_compile_options(test_speed_unit PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_speed_unit PRIVATE swgcore_val)
set_target_properties(test_speed_unit PROPERTIES LINKER_LANGUAGE CXX)

# test_speed_faults: dedicated fail-first fault-injection & phase-boundary closure suite for r1
# Class A #1 (atomic COMPDA/AC2 staging on DELHS/DELTM/cols D2H failure, CPU + CUDA + hosted C-ABI),
# Class A #2 (conv_step summary D2H fatal poison + retry/reset + 2-slot wet NaN peer isolation),
# Class A #3 (all 7 stop_after phases on actual executing SmemOnly specialization + invalid refusal),
# and debug SMEM 16B alignment at MSC=31. Links mutant-free release swgcore + -Wl,--wrap=cudaMemcpy.
add_executable(test_speed_faults test_speed_faults.cpp ${CMAKE_SOURCE_DIR}/src/abi/hooks_validation.cpp)
target_compile_options(test_speed_faults PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_speed_faults PRIVATE swgcore)
set_target_properties(test_speed_faults PROPERTIES LINKER_LANGUAGE CXX)
if(SWG_CUDA)
  target_link_options(test_speed_faults PRIVATE -Wl,--wrap=cudaMemcpy)
endif()

if(SWG_CUDA)
  add_library(speed_cuda_helpers STATIC speed_cuda_helpers.cu)
  target_include_directories(speed_cuda_helpers PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(speed_cuda_helpers PRIVATE ${SWG_DEFS})
  target_compile_options(speed_cuda_helpers PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                                    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
  target_link_libraries(speed_cuda_helpers PUBLIC swgcore)
  target_link_libraries(bench_speed PRIVATE speed_cuda_helpers)

  add_library(speed_cuda_helpers_val STATIC speed_cuda_helpers.cu)
  target_include_directories(speed_cuda_helpers_val PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(speed_cuda_helpers_val PRIVATE ${SWG_DEFS} SWG_VALIDATION_MUTANTS=1)
  target_compile_options(speed_cuda_helpers_val PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                                        $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
  target_link_libraries(speed_cuda_helpers_val PUBLIC swgcore_val)
  target_link_libraries(test_speed_unit PRIVATE speed_cuda_helpers_val)

  add_library(speed_cuda_helpers_prod STATIC speed_cuda_helpers.cu)
  target_include_directories(speed_cuda_helpers_prod PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(speed_cuda_helpers_prod PRIVATE ${SWG_DEFS_PROD})
  target_compile_options(speed_cuda_helpers_prod PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS_PROD}>
                                                         $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS_PROD}>)
  target_link_libraries(speed_cuda_helpers_prod PUBLIC swgcore_prod)
  target_link_libraries(bench_speed_prod PRIVATE speed_cuda_helpers_prod)
endif()
