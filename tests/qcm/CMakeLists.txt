# lane stage2-qcm-gen4 (M-S2D): QCM / GEN4 math, verbatim SWAN 41.51 .o CPU & CUDA 0-bit-diff tests.
# Included from the top-level CMakeLists.txt via a 1-line add_subdirectory(tests/qcm).

add_executable(test_qcm_math test_qcm_math.cpp)
target_include_directories(test_qcm_math PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_qcm_math PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_qcm_math PRIVATE m)
set_target_properties(test_qcm_math PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME qcm_math COMMAND test_qcm_math --quick)

# Locate the pinned serial SWAN 41.51 object directory (works in main checkout and any git worktree).
set(SWG_QCM_ORACLE_OBJ_DIR "" CACHE PATH "Directory holding pinned serial SWAN 41.51 *.o and *.mod files")
set(_qcm_obj_dir "${SWG_QCM_ORACLE_OBJ_DIR}")
if(NOT _qcm_obj_dir)
  if(EXISTS "${CMAKE_SOURCE_DIR}/oracle/build/serial/SwanQCM.o")
    set(_qcm_obj_dir "${CMAKE_SOURCE_DIR}/oracle/build/serial")
  else()
    execute_process(
      COMMAND git -C "${CMAKE_SOURCE_DIR}" rev-parse --git-common-dir
      OUTPUT_VARIABLE _qcm_git_common OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_qcm_git_common)
      if(IS_ABSOLUTE "${_qcm_git_common}")
        get_filename_component(_qcm_main_root "${_qcm_git_common}/.." ABSOLUTE)
      else()
        get_filename_component(_qcm_main_root "${CMAKE_SOURCE_DIR}/${_qcm_git_common}/.." ABSOLUTE)
      endif()
      if(EXISTS "${_qcm_main_root}/oracle/build/serial/SwanQCM.o")
        set(_qcm_obj_dir "${_qcm_main_root}/oracle/build/serial")
      endif()
    endif()
  endif()
endif()

find_program(_qcm_gfortran gfortran)
find_program(_qcm_objcopy objcopy)
find_program(_qcm_ar ar)

if(_qcm_obj_dir AND EXISTS "${_qcm_obj_dir}/SwanQCM.o" AND EXISTS "${_qcm_obj_dir}/swanmain.o"
   AND _qcm_gfortran AND _qcm_objcopy AND _qcm_ar)
  message(STATUS "QCM verbatim SWAN 41.51 reference objects: ${_qcm_obj_dir}")
  file(GLOB _qcm_raw_objs "${_qcm_obj_dir}/*.o")
  set(_qcm_other_objs "")
  foreach(_o IN LISTS _qcm_raw_objs)
    get_filename_component(_bn "${_o}" NAME)
    if(NOT _bn STREQUAL "swanmain.o")
      list(APPEND _qcm_other_objs "${_o}")
    endif()
  endforeach()

  set(_qcm_nomain_o "${CMAKE_CURRENT_BINARY_DIR}/swanmain_nomain.o")
  set(_qcm_ref_a "${CMAKE_CURRENT_BINARY_DIR}/libqcm_swanref.a")
  set(_qcm_bridge_o "${CMAKE_CURRENT_BINARY_DIR}/qcm_ref_bridge.o")

  add_custom_command(
    OUTPUT "${_qcm_nomain_o}"
    COMMAND "${_qcm_objcopy}" --redefine-sym main=swan_orig_main --redefine-sym MAIN__=swan_orig_MAIN__
            "${_qcm_obj_dir}/swanmain.o" "${_qcm_nomain_o}"
    DEPENDS "${_qcm_obj_dir}/swanmain.o"
    COMMENT "QCM: redefining main/MAIN__ on scratch copy of pinned swanmain.o"
    VERBATIM)

  add_custom_command(
    OUTPUT "${_qcm_ref_a}"
    COMMAND ${CMAKE_COMMAND} -E rm -f "${_qcm_ref_a}"
    COMMAND "${_qcm_ar}" rcs "${_qcm_ref_a}" "${_qcm_nomain_o}" ${_qcm_other_objs}
    DEPENDS "${_qcm_nomain_o}" ${_qcm_other_objs}
    COMMENT "QCM: archiving verbatim SWAN 41.51 reference objects (libqcm_swanref.a)"
    VERBATIM)

  add_custom_command(
    OUTPUT "${_qcm_bridge_o}"
    COMMAND "${_qcm_gfortran}" -O -w -fno-second-underscore -fallow-argument-mismatch -ffree-line-length-none
            -I "${_qcm_obj_dir}" -J "${CMAKE_CURRENT_BINARY_DIR}"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/qcm_ref_bridge.f90" -o "${_qcm_bridge_o}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/qcm_ref_bridge.f90" "${_qcm_obj_dir}/swanqcm.mod"
    COMMENT "QCM: compiling thin ISO_C_BINDING bridge against pinned SWAN 41.51 .mod"
    VERBATIM)

  add_custom_target(qcm_swanref_objs DEPENDS "${_qcm_bridge_o}" "${_qcm_ref_a}")

  add_executable(test_qcm_cpu test_qcm_cpu.cpp)
  add_dependencies(test_qcm_cpu qcm_swanref_objs)
  target_include_directories(test_qcm_cpu PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(test_qcm_cpu PRIVATE ${SWG_CXX_FLAGS})
  target_link_libraries(test_qcm_cpu PRIVATE "${_qcm_bridge_o}" "${_qcm_ref_a}" gfortran m)
  set_target_properties(test_qcm_cpu PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME qcm_cpu COMMAND test_qcm_cpu)

  if(SWG_CUDA)
    add_executable(test_qcm_cuda test_qcm_cuda.cu)
    add_dependencies(test_qcm_cuda qcm_swanref_objs)
    target_include_directories(test_qcm_cuda PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(test_qcm_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
      $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS} -Wno-deprecated-gpu-targets -Xptxas=-warn-spills,-warn-lmem-usage,-Werror>)
    target_link_libraries(test_qcm_cuda PRIVATE "${_qcm_bridge_o}" "${_qcm_ref_a}" CUDA::cudart gfortran m)
    set_target_properties(test_qcm_cuda PROPERTIES LINKER_LANGUAGE CXX)
  endif()
else()
  message(STATUS "QCM verbatim SWAN 41.51 .o tests skipped (oracle/build/serial/*.o or gfortran not found)")
endif()
