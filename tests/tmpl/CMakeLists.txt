# lane m1a-tmpl unit, integration, mutant, spill, and one-DSO-per-process tests (ADR-0006 §§1, 3, 4).

add_executable(test_tmpl_meta test_tmpl_meta.cpp)
target_compile_options(test_tmpl_meta PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_tmpl_meta PRIVATE swgcore)
set_target_properties(test_tmpl_meta PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME tmpl_meta COMMAND test_tmpl_meta)

# test_tmpl_batch: B>64 (0/1/63/64/65), CaseState, TTaskGeom/State, DirFast/FreqFast,
# all 4 CUDA executors, CaseHandle-flip mutant, EmptyPointFn 0-slot, and -Wl,--wrap graph rollback
# (fault hooks live strictly in this test executable, NEVER in release libraries!).
add_executable(test_tmpl_batch test_tmpl_batch.cpp)
target_compile_options(test_tmpl_batch PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_tmpl_batch PRIVATE swgcore)
set_target_properties(test_tmpl_batch PROPERTIES LINKER_LANGUAGE CXX)
if(SWG_CUDA)
  target_link_options(test_tmpl_batch PRIVATE
    -Wl,--wrap=cudaMemcpy
    -Wl,--wrap=cudaGraphExecKernelNodeSetParams)
endif()

# test_tmpl_spill: links validation-only swg_spill_val + swgcore_val (SpillPhase == NoSpill bitwise,
# oracle phase snapshot comparison, phase corruption & stale-input/missing-handoff mutants).
add_executable(test_tmpl_spill test_tmpl_spill.cpp)
target_compile_definitions(test_tmpl_spill PRIVATE SWG_VALIDATION_MUTANTS=1)
target_compile_options(test_tmpl_spill PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_tmpl_spill PRIVATE swgcore_val swg_spill_val)
set_target_properties(test_tmpl_spill PROPERTIES LINKER_LANGUAGE CXX)

# test_tmpl_dso: one-DSO-per-process enforcement (direct dlopen RTLD_LOCAL + transitive DT_NEEDED).
add_library(test_dep_strict SHARED test_dep_dso.cpp)
target_include_directories(test_dep_strict PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_dep_strict PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_dep_strict PRIVATE swg_host)
set_target_properties(test_dep_strict PROPERTIES LINKER_LANGUAGE CXX)

add_library(test_dep_prod SHARED test_dep_dso.cpp)
target_include_directories(test_dep_prod PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(test_dep_prod PRIVATE ${SWG_DEFS_PROD})
target_compile_options(test_dep_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
target_link_libraries(test_dep_prod PRIVATE swg_host_prod)
set_target_properties(test_dep_prod PROPERTIES LINKER_LANGUAGE CXX)

add_executable(test_tmpl_dso test_tmpl_dso.cpp)
target_include_directories(test_tmpl_dso PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_tmpl_dso PRIVATE ${SWG_CXX_FLAGS})
target_link_libraries(test_tmpl_dso PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(test_tmpl_dso swg_host swg_host_prod test_dep_strict test_dep_prod)
set_target_properties(test_tmpl_dso PROPERTIES LINKER_LANGUAGE CXX)
