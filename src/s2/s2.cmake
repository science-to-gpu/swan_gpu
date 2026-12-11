# lane stage2-s2-structured (M-S2W1): single-source CPU+CUDA Stage-2 Full-SWAN Structured Executor.
#   swgs2      release static library (SWG_S2_MUTANTS=0: zero mutant arms compiled in)
#   swgs2_val  validation static library (SWG_S2_MUTANTS=1: live mutant gates only)
#   test_s2_exec / test_s2_exec_val  capsule + permuted-within-level + fail-closed + mutant harness
set(SWG_S2_SOURCES
    ${CMAKE_SOURCE_DIR}/src/s2/s2_case.cpp
    ${CMAKE_SOURCE_DIR}/src/s2/s2_exec.cpp)
if(SWG_CUDA)
  list(APPEND SWG_S2_SOURCES ${CMAKE_SOURCE_DIR}/src/s2/s2_exec_cuda.cu)
else()
  list(APPEND SWG_S2_SOURCES ${CMAKE_SOURCE_DIR}/src/s2/s2_exec_nocuda.cpp)
endif()

foreach(lib swgs2 swgs2_val)
  add_library(${lib} STATIC ${SWG_S2_SOURCES})
  target_include_directories(${lib} PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_options(${lib} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS} -ffp-contract=off -fvisibility=hidden>
    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS} -Wno-deprecated-gpu-targets -Xptxas=-warn-spills,-warn-lmem-usage,-Werror -Xcompiler=-fvisibility=hidden>)
  target_link_libraries(${lib} PUBLIC swgcore swg_nl)
  if(SWG_CUDA)
    target_link_libraries(${lib} PUBLIC CUDA::cudart)
  endif()
  set_target_properties(${lib} PROPERTIES LINKER_LANGUAGE CXX)
endforeach()
target_compile_definitions(swgs2 PRIVATE SWG_S2_MUTANTS=0)
target_compile_definitions(swgs2_val PRIVATE SWG_S2_MUTANTS=1)

foreach(t test_s2_exec test_s2_exec_val)
  add_executable(${t} ${CMAKE_SOURCE_DIR}/tests/s2/test_s2_exec.cpp)
  target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS} -ffp-contract=off>)
  set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CXX)
endforeach()
target_link_libraries(test_s2_exec PRIVATE swgs2)
target_link_libraries(test_s2_exec_val PRIVATE swgs2_val)
target_compile_definitions(test_s2_exec PRIVATE SWG_S2_MUTANTS=0)
target_compile_definitions(test_s2_exec_val PRIVATE SWG_S2_MUTANTS=1)

add_test(NAME s2_exec_smoke COMMAND test_s2_exec --smoke)

# lane stage2-s2-session-glue (M-S2G): hosted S2Session (src/abi/s2_session.cpp, FINDINGS E46) as the 4th slice of
# swg_create. The Stage-2 executor objects join swgcore / swgcore_val (and thus libswg_host*.so) as RELEASE objects
# (SWG_S2_MUTANTS undefined = 0: zero mutant arms); the prod core gets only the refusing session stub (no Stage-2
# executor in the prod FP profile). Host table builders keep -ffp-contract=off; the CUDA executor keeps 0 spills.
set(SWG_S2_HOST_SOURCES
    ${CMAKE_SOURCE_DIR}/src/abi/s2_session.cpp
    ${CMAKE_SOURCE_DIR}/src/s2/s2_case.cpp
    ${CMAKE_SOURCE_DIR}/src/s2/s2_exec.cpp)
if(SWG_CUDA)
  list(APPEND SWG_S2_HOST_SOURCES ${CMAKE_SOURCE_DIR}/src/s2/s2_exec_cuda.cu)
  set_source_files_properties(${CMAKE_SOURCE_DIR}/src/s2/s2_exec_cuda.cu PROPERTIES COMPILE_OPTIONS
    "-Wno-deprecated-gpu-targets;$<$<NOT:$<CONFIG:Debug>>:-Xptxas=-warn-spills,-warn-lmem-usage,-Werror>")
else()
  list(APPEND SWG_S2_HOST_SOURCES ${CMAKE_SOURCE_DIR}/src/s2/s2_exec_nocuda.cpp)
endif()
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/s2/s2_case.cpp ${CMAKE_SOURCE_DIR}/src/s2/s2_exec.cpp
                            ${CMAKE_SOURCE_DIR}/src/s2/s2_exec_nocuda.cpp
                            PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_sources(swgcore PRIVATE ${SWG_S2_HOST_SOURCES})
if(TARGET swgcore_val)
  target_sources(swgcore_val PRIVATE ${SWG_S2_HOST_SOURCES})
endif()
if(TARGET swgcore_prod)
  target_sources(swgcore_prod PRIVATE ${CMAKE_SOURCE_DIR}/src/abi/s2_session.cpp)
endif()

# Prepared-session test: E46 contract, warm continuation, failed replacement, SWG_ERR_BUSY / token expiry across the
# 4 session families, release refusal. Validation core (SWG_ADMIT hooks) + a release twin for the refusal checks.
if(TARGET swgcore_val)
  add_executable(test_s2_session ${CMAKE_SOURCE_DIR}/tests/s2/test_s2_session.cpp ${CMAKE_SOURCE_DIR}/src/abi/hooks_validation.cpp)
  target_compile_options(test_s2_session PRIVATE ${SWG_CXX_FLAGS})
  target_compile_definitions(test_s2_session PRIVATE SWG_S2_SESSION_VALIDATION=1)
  target_link_libraries(test_s2_session PRIVATE swgcore_val)
  set_target_properties(test_s2_session PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME s2_session COMMAND test_s2_session)
endif()
add_executable(test_s2_session_release ${CMAKE_SOURCE_DIR}/tests/s2/test_s2_session.cpp)
target_compile_options(test_s2_session_release PRIVATE ${SWG_CXX_FLAGS})
target_compile_definitions(test_s2_session_release PRIVATE SWG_S2_SESSION_VALIDATION=0)
target_link_libraries(test_s2_session_release PRIVATE swgcore)
set_target_properties(test_s2_session_release PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME s2_session_release COMMAND test_s2_session_release)
