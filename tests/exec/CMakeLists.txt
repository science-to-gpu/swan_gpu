# Tests and tools of lane m1a-exec (executors, ready queue, layout, point mapping).
# Included from the top-level CMakeLists.txt (add_subdirectory(tests/exec)).

# --- protocol proofs on the host (no GPU): model checker, thread stress, ThreadSanitizer -----------
add_executable(test_dag test_dag.cpp)
target_compile_options(test_dag PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_dag PRIVATE swgcore)
add_test(NAME exec_dag COMMAND test_dag)

# header-only protocol + model: no library, no sanitizer of the preset (the state space is large)
add_executable(test_queue_model test_queue_model.cpp)
target_include_directories(test_queue_model PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_queue_model PRIVATE ${SWG_CXX_FLAGS} -O2)
add_test(NAME exec_queue_model COMMAND test_queue_model)
set_tests_properties(exec_queue_model PROPERTIES TIMEOUT 900)

# the same protocol code under real host threads; three builds of one source
find_package(Threads REQUIRED)
set(SWG_QT_SOURCES test_queue_threads.cpp ${CMAKE_SOURCE_DIR}/src/sched/sched.cpp ${CMAKE_SOURCE_DIR}/src/sched/dag.cpp)
foreach(variant plain tsan weak)
  set(tgt test_queue_threads_${variant})
  add_executable(${tgt} ${SWG_QT_SOURCES})
  target_include_directories(${tgt} PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_compile_options(${tgt} PRIVATE ${SWG_CXX_FLAGS} -O2 -g)
  target_link_libraries(${tgt} PRIVATE Threads::Threads)
  if(NOT variant STREQUAL "plain")
    target_compile_options(${tgt} PRIVATE -fsanitize=thread)
    target_link_options(${tgt} PRIVATE -fsanitize=thread)
    target_compile_definitions(${tgt} PRIVATE SWG_TSAN=1)
  endif()
endforeach()
target_compile_definitions(test_queue_threads_weak PRIVATE SWG_RQ_WEAK_ORDERS=1)
add_test(NAME exec_queue_threads COMMAND test_queue_threads_plain)
add_test(NAME exec_queue_threads_tsan COMMAND test_queue_threads_tsan --quick)
# negative control: with every memory order weakened to relaxed ThreadSanitizer must report a data race
add_test(NAME exec_queue_threads_weak_orders_race COMMAND test_queue_threads_weak)
set_tests_properties(exec_queue_threads_weak_orders_race PROPERTIES PASS_REGULAR_EXPRESSION "ThreadSanitizer: data race")
set_tests_properties(exec_queue_threads exec_queue_threads_tsan exec_queue_threads_weak_orders_race PROPERTIES TIMEOUT 900 RUN_SERIAL TRUE)

# --- driver of the lane: correctness matrix, mutants, paired timing (cuda variants need the GPU lock) ---
add_executable(swg-exec swg_exec.cpp)
set_target_properties(swg-exec PROPERTIES LINKER_LANGUAGE CXX)
target_compile_options(swg-exec PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(swg-exec PRIVATE swgcore)

# --- fail-closed backend boundary: illegal active-case lists, cardinality / launch arithmetic, tables,
# debug poisoning (cpu part as a ctest; the cuda part needs the GPU lock and is run by the gate) ---
add_executable(test_exec_guard test_exec_guard.cpp)
set_target_properties(test_exec_guard PROPERTIES LINKER_LANGUAGE CXX)
target_compile_options(test_exec_guard PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_exec_guard PRIVATE swgcore)
if(SWG_CUDA)
  # Test-only CUDA API interposer for H2 rollback/fatal-latch fault injection (ADR-0006 §4: zero fault hooks in libswg_host.so).
  target_link_options(test_exec_guard PRIVATE -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaGraphExecKernelNodeSetParams)
endif()
add_test(NAME exec_guard COMMAND test_exec_guard --backend cpu)
