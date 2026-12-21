# The three validation-only TUs otherwise embed NVCC's per-process
# random suffix in their anonymous namespace symbols. No image editing.
function(s2_repro)
  foreach(target swg_m1pos_val swg_coastal_val swg_xnl_val)
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-frandom-seed=${target}>")
  endforeach()
endfunction()
cmake_language(DEFER CALL s2_repro)
