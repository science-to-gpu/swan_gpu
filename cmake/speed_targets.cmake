# lane m1a-speed: validation-only swg-replay-val target (B4 closure: fault-injection switches
# compiled out of release swg-replay / swg-replay-prod and NEVER installed) and tests/perf.
# Included from CMakeLists.txt via a single disjoint line.

add_executable(swg-replay-val tools/swg-replay/main.cpp)
set_target_properties(swg-replay-val PROPERTIES LINKER_LANGUAGE CXX)
target_compile_definitions(swg-replay-val PRIVATE ${SWG_DEFS} SWG_REPLAY_VAL=1 SWG_VALIDATION_MUTANTS=1)
target_compile_options(swg-replay-val PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(swg-replay-val PRIVATE swgcore_val swg_spill_val)

if(EXISTS ${CMAKE_SOURCE_DIR}/tests/perf/CMakeLists.txt)
  add_subdirectory(tests/perf)
endif()
