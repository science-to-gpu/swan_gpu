# ADR-0008 Mode-2 Fast XNL/WRT Tests & Head-to-Head Benchmarks (Lane xnl-fast-mode / xnl-crown-integrate)
add_executable(derisk_fast_cpu derisk_fast_cpu.cpp)
target_compile_options(derisk_fast_cpu PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(derisk_fast_cpu PRIVATE swgcore)
set_target_properties(derisk_fast_cpu PROPERTIES LINKER_LANGUAGE CXX)

if(SWG_CUDA)
  add_executable(test_xnl_fast test_xnl_fast.cu)
  target_compile_options(test_xnl_fast PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS} -Wno-deprecated-gpu-targets $<$<NOT:$<CONFIG:Debug>>:-Xptxas=-warn-spills,-warn-lmem-usage,-Werror>>)
  target_link_libraries(test_xnl_fast PRIVATE swgcore CUDA::cudart)
  set_target_properties(test_xnl_fast PROPERTIES LINKER_LANGUAGE CXX)
endif()
