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
