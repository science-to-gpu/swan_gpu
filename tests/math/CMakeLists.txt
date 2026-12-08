# lane m1b-math targets (isolated in tests/math/ for zero merge conflicts)
find_package(Threads REQUIRED)

add_executable(test_math_cpu test_math_cpu.cpp)
target_compile_options(test_math_cpu PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_math_cpu PRIVATE swgcore Threads::Threads)
set_target_properties(test_math_cpu PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME math_cpu COMMAND test_math_cpu --quick)

if(SWG_CUDA)
  add_executable(test_math_cuda test_math_cuda.cu)
  target_compile_options(test_math_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
  target_link_libraries(test_math_cuda PRIVATE swgcore CUDA::cudart Threads::Threads)
  set_target_properties(test_math_cuda PROPERTIES LINKER_LANGUAGE CXX)

  # Separate AOT profile executables with distinct compile-time profiles & ELF GNU build IDs (MEDIUM 9, ADR-0006 §4)
  add_executable(bench_math_cuda_strict bench_math_cuda.cu)
  target_compile_definitions(bench_math_cuda_strict PRIVATE SWG_MATH_PROD=0 SWG_MATH_PROFILE_ID="strict")
  target_compile_options(bench_math_cuda_strict PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
  target_link_options(bench_math_cuda_strict PRIVATE -Wl,--build-id=sha1)
  target_link_libraries(bench_math_cuda_strict PRIVATE swgcore CUDA::cudart)
  set_target_properties(bench_math_cuda_strict PROPERTIES LINKER_LANGUAGE CXX)

  add_executable(bench_math_cuda_prod bench_math_cuda.cu)
  target_compile_definitions(bench_math_cuda_prod PRIVATE SWG_MATH_PROD=1 SWG_MATH_PROFILE_ID="prod")
  target_compile_options(bench_math_cuda_prod PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
  target_link_options(bench_math_cuda_prod PRIVATE -Wl,--build-id=sha1)
  target_link_libraries(bench_math_cuda_prod PRIVATE swgcore CUDA::cudart)
  set_target_properties(bench_math_cuda_prod PROPERTIES LINKER_LANGUAGE CXX)
endif()
