# lane stage2-unstruct-exec (M-S2B): single-source CPU+CUDA OPTG=5 unstructured mesh executor.
#   swgunstruct      release static library (SWG_UNSTRUCT_MUTANTS=0: zero mutant arms compiled in)
#   swgunstruct_val  validation static library (SWG_UNSTRUCT_MUTANTS=1: live mutant gates only)
#   test_unstruct_exec / test_unstruct_exec_val  capsule + permuted-within-level + mutant harness
set(SWG_UNSTRUCT_SOURCES
    ${CMAKE_SOURCE_DIR}/src/unstruct/unstruct_case.cpp
    ${CMAKE_SOURCE_DIR}/src/unstruct/unstruct_exec.cpp)
if(SWG_CUDA)
  list(APPEND SWG_UNSTRUCT_SOURCES ${CMAKE_SOURCE_DIR}/src/unstruct/unstruct_exec_cuda.cu)
else()
  list(APPEND SWG_UNSTRUCT_SOURCES ${CMAKE_SOURCE_DIR}/src/unstruct/unstruct_exec_nocuda.cpp)
endif()

foreach(lib swgunstruct swgunstruct_val)
  add_library(${lib} STATIC ${SWG_UNSTRUCT_SOURCES})
  target_include_directories(${lib} PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_options(${lib} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS} -ffp-contract=off -fvisibility=hidden>
    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS} -Xptxas=-warn-spills,-warn-lmem-usage,-Werror -Xcompiler=-fvisibility=hidden>)
  target_link_libraries(${lib} PUBLIC swgcore swg_nl)
  if(SWG_CUDA)
    target_link_libraries(${lib} PUBLIC CUDA::cudart)
  endif()
  set_target_properties(${lib} PROPERTIES LINKER_LANGUAGE CXX)
endforeach()
target_compile_definitions(swgunstruct PRIVATE SWG_UNSTRUCT_MUTANTS=0)
target_compile_definitions(swgunstruct_val PRIVATE SWG_UNSTRUCT_MUTANTS=1)

foreach(t test_unstruct_exec test_unstruct_exec_val)
  add_executable(${t} ${CMAKE_SOURCE_DIR}/tests/unstruct/test_unstruct_exec.cpp)
  target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS} -ffp-contract=off>)
  set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CXX)
endforeach()
target_link_libraries(test_unstruct_exec PRIVATE swgunstruct)
target_link_libraries(test_unstruct_exec_val PRIVATE swgunstruct_val)
target_compile_definitions(test_unstruct_exec PRIVATE SWG_UNSTRUCT_MUTANTS=0)
target_compile_definitions(test_unstruct_exec_val PRIVATE SWG_UNSTRUCT_MUTANTS=1)

add_test(NAME unstruct_exec_smoke COMMAND test_unstruct_exec --smoke)

# lane v24-unstruct-promo (SWAN_GPU v2.4.0): OPTG=5 release scope (unstruct_release_scope + UnstructSession release_only).
#   test_unstruct_session          validation core (SWG_ADMIT hooks): V24a-c + validation-path narrowing check
#   test_unstruct_session_release  release core (no hooks): V24a-c + V24d release swg_create (gate first)
if(TARGET swgcore_val)
  add_executable(test_unstruct_session ${CMAKE_SOURCE_DIR}/tests/unstruct/test_unstruct_session.cpp
                 ${CMAKE_SOURCE_DIR}/src/abi/hooks_validation.cpp)
  target_compile_options(test_unstruct_session PRIVATE ${SWG_CXX_FLAGS})
  target_compile_definitions(test_unstruct_session PRIVATE SWG_UNSTRUCT_SESSION_VALIDATION=1)
  target_link_libraries(test_unstruct_session PRIVATE swgcore_val)
  set_target_properties(test_unstruct_session PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME unstruct_session COMMAND test_unstruct_session)
endif()
add_executable(test_unstruct_session_release ${CMAKE_SOURCE_DIR}/tests/unstruct/test_unstruct_session.cpp)
target_compile_options(test_unstruct_session_release PRIVATE ${SWG_CXX_FLAGS})
target_compile_definitions(test_unstruct_session_release PRIVATE SWG_UNSTRUCT_SESSION_VALIDATION=0)
target_link_libraries(test_unstruct_session_release PRIVATE swgcore)
set_target_properties(test_unstruct_session_release PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME unstruct_session_release COMMAND test_unstruct_session_release)
