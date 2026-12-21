# Invoked via -DCMAKE_PROJECT_swan_gpu_INCLUDE=<abs path> (zero edits to root CMakeLists.txt).
function(swg_add_g5_lite)
  add_executable(g5_eval EXCLUDE_FROM_ALL tests/adjoint/g5_lite/g5_eval.cpp)
  target_link_libraries(g5_eval PRIVATE swgcore)
  target_include_directories(g5_eval PRIVATE tests/adjoint)
  target_compile_options(g5_eval PRIVATE -Wall -Wextra -Wpedantic -Werror -fno-fast-math -ffp-contract=off)
  set_target_properties(g5_eval PROPERTIES LINKER_LANGUAGE CXX)
endfunction()
cmake_language(DEFER CALL swg_add_g5_lite)
