# lane stage2-xnl-exact (M-S2C): XNL / WRT Exact Quadruplets + MDIA + SWSNL8 tests
# Isolated in tests/xnl/ for zero merge conflict with other Stage-2 lanes.

add_executable(test_xnl_cpu test_xnl.cpp)
target_compile_options(test_xnl_cpu PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_xnl_cpu PRIVATE swgcore)
set_target_properties(test_xnl_cpu PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME xnl_cpu_self COMMAND test_xnl_cpu --self-test)

if(SWG_CUDA)
  add_executable(test_xnl_cuda test_xnl_cuda.cu)
  target_compile_options(test_xnl_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-warn-spills,-warn-lmem-usage,-Werror>)
  target_link_libraries(test_xnl_cuda PRIVATE swgcore CUDA::cudart)
  set_target_properties(test_xnl_cuda PROPERTIES LINKER_LANGUAGE CXX)
endif()
