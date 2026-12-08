# lane m1a-tmpl: separate strict/prod DSOs (ADR-0006 §4, K8), validation-only spill libraries,
# separate-process prod differential replay binary, relocatable install rules, and tests/tmpl.
# Included from CMakeLists.txt via a single disjoint line (does not touch m0-floor sections).

# --- Strip hidden conda.specs -rpath from installed ELFs so cmake --install writes pure $ORIGIN RUNPATHs
set(SWG_RELOC_LINK_OPTS -Wl,--enable-new-dtags)
set(SWG_RELOC_BUILD_RPATH "")
execute_process(
  COMMAND ${CMAKE_CXX_COMPILER} -print-libgcc-file-name
  OUTPUT_VARIABLE _swg_libgcc_path
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
if(_swg_libgcc_path)
  get_filename_component(_swg_gcc_dir "${_swg_libgcc_path}" DIRECTORY)
  if(EXISTS "${_swg_gcc_dir}/conda.specs")
    file(READ "${_swg_gcc_dir}/conda.specs" _swg_conda_specs)
    string(REGEX MATCH "-rpath ([^ }]+)" _swg_rpath_match "${_swg_conda_specs}")
    if(CMAKE_MATCH_1)
      set(SWG_RELOC_BUILD_RPATH "${CMAKE_MATCH_1}")
    endif()
    string(REGEX REPLACE "-rpath [^ }]+" "" _swg_norpath_specs "${_swg_conda_specs}")
    set(SWG_NORPATH_SPECS "${CMAKE_BINARY_DIR}/norpath.specs")
    file(WRITE "${SWG_NORPATH_SPECS}" "${_swg_norpath_specs}")
    list(APPEND SWG_RELOC_LINK_OPTS "-specs=${SWG_NORPATH_SPECS}")
  endif()
endif()

# --- Strict target hardening (hidden CUDA host visibility, GNU Build ID, relocatable install RPATH)
if(SWG_CUDA)
  target_compile_options(swgcore PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden>)
  target_compile_options(swgcore_val PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden>)
endif()
target_link_options(swg_host PRIVATE -Wl,--build-id=sha1 ${SWG_RELOC_LINK_OPTS})
target_link_options(swg_host_val PRIVATE -Wl,--build-id=sha1)
target_link_options(swg-replay PRIVATE ${SWG_RELOC_LINK_OPTS})
set_target_properties(swg_host PROPERTIES
  NO_SONAME OFF
  BUILD_RPATH "${SWG_RELOC_BUILD_RPATH}"
  INSTALL_RPATH "$ORIGIN"
  BUILD_WITH_INSTALL_RPATH OFF)
set_target_properties(swg-replay PROPERTIES
  BUILD_RPATH "${SWG_RELOC_BUILD_RPATH}"
  INSTALL_RPATH "$ORIGIN/../lib"
  BUILD_WITH_INSTALL_RPATH OFF)

# --- Prod FP profile core & DSO (ADR-0006 §4, K8: targeted FMA allowed, ZERO -use_fast_math / -ffast-math)
set(SWG_CXX_FLAGS_PROD -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror
                       -ffp-contract=fast -fno-fast-math -fvisibility=hidden)
set(SWG_DEFS_PROD ${SWG_DEFS} SWG_FP_PROFILE_PROD=1 SWG_MATH_PROD=1)
if(SWG_CUDA)
  set(SWG_CUDA_FLAGS_PROD --fmad=true -Werror all-warnings
                          -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=fast,-fvisibility=hidden)
endif()

add_library(swgcore_prod STATIC ${SWG_SOURCES})
target_include_directories(swgcore_prod PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(swgcore_prod PUBLIC ${SWG_DEFS_PROD})
target_compile_options(swgcore_prod PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS_PROD}>
                                            $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS_PROD}>)
if(SWG_SANITIZE)
  target_compile_options(swgcore_prod PUBLIC ${SWG_SAN_FLAGS})
  target_link_options(swgcore_prod PUBLIC ${SWG_SAN_FLAGS})
endif()
if(SWG_CUDA)
  target_link_libraries(swgcore_prod PUBLIC CUDA::cudart)
endif()

# Release prod shared library: distinct SONAME (libswg_host_prod.so), distinct GNU Build ID, C-ABI-only exports,
# ZERO validation hooks, ZERO SpillPhase instrumentation.
add_library(swg_host_prod SHARED src/abi/host_exports.cpp)
target_compile_definitions(swg_host_prod PRIVATE ${SWG_DEFS_PROD})
target_compile_options(swg_host_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
target_link_libraries(swg_host_prod PRIVATE -Wl,--whole-archive swgcore_prod -Wl,--no-whole-archive)
target_link_options(swg_host_prod PRIVATE -Wl,--version-script=${CMAKE_SOURCE_DIR}/src/abi/swg.map
                                          -Wl,--no-undefined -Wl,--build-id=sha1 ${SWG_RELOC_LINK_OPTS})
if(NOT SWG_SANITIZE)
  target_link_options(swg_host_prod PRIVATE -static-libstdc++ -static-libgcc)
endif()
set_target_properties(swg_host_prod PROPERTIES
  OUTPUT_NAME swg_host_prod
  NO_SONAME OFF
  LINK_DEPENDS ${CMAKE_SOURCE_DIR}/src/abi/swg.map
  LINKER_LANGUAGE CXX
  BUILD_RPATH "${SWG_RELOC_BUILD_RPATH}"
  INSTALL_RPATH "$ORIGIN"
  BUILD_WITH_INSTALL_RPATH OFF)

# Validation variant of prod DSO (build/<preset>/val/libswg_host_prod.so; NEVER installed into release runtime!)
add_library(swg_host_prod_val SHARED src/abi/host_exports.cpp src/abi/hooks_validation.cpp)
target_compile_definitions(swg_host_prod_val PRIVATE ${SWG_DEFS_PROD})
target_compile_options(swg_host_prod_val PRIVATE ${SWG_CXX_FLAGS_PROD})
target_link_libraries(swg_host_prod_val PRIVATE -Wl,--whole-archive swgcore_prod -Wl,--no-whole-archive)
target_link_options(swg_host_prod_val PRIVATE -Wl,--version-script=${CMAKE_SOURCE_DIR}/src/abi/swg.map
                                              -Wl,--no-undefined -Wl,--build-id=sha1)
if(NOT SWG_SANITIZE)
  target_link_options(swg_host_prod_val PRIVATE -static-libstdc++ -static-libgcc)
endif()
set_target_properties(swg_host_prod_val PROPERTIES
  OUTPUT_NAME swg_host_prod
  NO_SONAME OFF
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/val
  LINK_DEPENDS ${CMAKE_SOURCE_DIR}/src/abi/swg.map
  LINKER_LANGUAGE CXX)

# --- Compile-time split Spill libraries (ADR-0006 §4, B4/Class-A #6 closure):
#   - swg_spill_ro / swg_spill_ro_prod (SpillReadOnly, ZERO corrupt_* fields/code) -> swg-replay / swg-replay-prod
#   - swg_spill_val (SWG_VALIDATION_MUTANTS=1, SpillPhase) -> swg-replay-val / test_tmpl_spill ONLY!
# NEVER linked into swgcore, swgcore_prod, libswg_host.so, or libswg_host_prod.so!
set(SWG_SPILL_SOURCES src/point/tspill_val.cpp)
if(SWG_CUDA)
  list(APPEND SWG_SPILL_SOURCES src/point/tspill_val.cu)
endif()

add_library(swg_spill_ro STATIC ${SWG_SPILL_SOURCES})
target_include_directories(swg_spill_ro PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(swg_spill_ro PRIVATE ${SWG_DEFS})
target_compile_options(swg_spill_ro PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                            $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
target_link_libraries(swg_spill_ro PUBLIC swgcore)

add_library(swg_spill_ro_prod STATIC ${SWG_SPILL_SOURCES})
target_include_directories(swg_spill_ro_prod PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(swg_spill_ro_prod PRIVATE ${SWG_DEFS_PROD})
target_compile_options(swg_spill_ro_prod PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS_PROD}>
                                                 $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS_PROD}>)
target_link_libraries(swg_spill_ro_prod PUBLIC swgcore_prod)

add_library(swg_spill_val STATIC ${SWG_SPILL_SOURCES})
target_include_directories(swg_spill_val PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(swg_spill_val PRIVATE ${SWG_DEFS} SWG_VALIDATION_MUTANTS=1)
target_compile_options(swg_spill_val PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                             $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
target_link_libraries(swg_spill_val PUBLIC swgcore_val)

# Shipped swg-replay / swg-replay-prod link STRICTLY read-only swg_spill_ro / swg_spill_ro_prod!
target_link_libraries(swg-replay PRIVATE swg_spill_ro)

add_executable(swg-replay-prod tools/swg-replay/main.cpp)
set_target_properties(swg-replay-prod PROPERTIES
  LINKER_LANGUAGE CXX
  BUILD_RPATH "${SWG_RELOC_BUILD_RPATH}"
  INSTALL_RPATH "$ORIGIN/../lib"
  BUILD_WITH_INSTALL_RPATH OFF)
target_link_options(swg-replay-prod PRIVATE ${SWG_RELOC_LINK_OPTS})
target_compile_definitions(swg-replay-prod PRIVATE ${SWG_DEFS_PROD})
target_compile_options(swg-replay-prod PRIVATE ${SWG_CXX_FLAGS_PROD})
target_link_libraries(swg-replay-prod PRIVATE swgcore_prod swg_spill_ro_prod)

# --- Relocatable install rules (used by scripts/install_runtime.sh; ADR-0002 §5 row 9)
install(TARGETS swg_host swg_host_prod LIBRARY DESTINATION lib)
install(TARGETS swg-replay RUNTIME DESTINATION bin)

if(EXISTS ${CMAKE_SOURCE_DIR}/tests/tmpl/CMakeLists.txt)
  add_subdirectory(tests/tmpl)
endif()
