# Lane m1b-coastal-core: validation-only gate-mutant executors and the oracle-fixture tools of the coastal slice.
#
# Gate mutants (ADR-0006 §4 release isolation, Block-1 r1 Class A): the mutant arms of CoastalPointFn are a
# template flag (kMutants). The release objects of swgcore / swgcore_prod (-> libswg_host.so, libswg_host_prod.so)
# instantiate CoastalPointFn<..., false> only: the arms do not exist in their host code or SASS
# (tests/m1b_coastal/audit_release.py checks both). swg_coastal_val[_prod] compile the two executor sources again
# with SWG_COASTAL_MUTANTS=1 (CoastalPointFn<..., true>, factories make_cexec_*_mut) and are linked ONLY into the
# validation DSOs build/<preset>/val/libswg_host[_prod].so and the coastal test tools; never installed.
set(SWG_COASTAL_VAL_SOURCES src/point/coastal_exec_cpu.cpp)
if(SWG_CUDA)
  list(APPEND SWG_COASTAL_VAL_SOURCES src/point/coastal_exec_cuda.cu)
endif()

add_library(swg_coastal_val STATIC ${SWG_COASTAL_VAL_SOURCES})
target_compile_definitions(swg_coastal_val PRIVATE SWG_COASTAL_MUTANTS=1)
target_compile_options(swg_coastal_val PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}>
                                               $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS} -Xcompiler=-fvisibility=hidden>)
target_link_libraries(swg_coastal_val PUBLIC swgcore)

add_library(swg_coastal_val_prod STATIC ${SWG_COASTAL_VAL_SOURCES})
target_compile_definitions(swg_coastal_val_prod PRIVATE SWG_COASTAL_MUTANTS=1)
target_compile_options(swg_coastal_val_prod PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS_PROD}>
                                                    $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS_PROD}>)
target_link_libraries(swg_coastal_val_prod PUBLIC swgcore_prod)

# validation DSOs only (the release swg_host / swg_host_prod never see these archives)
target_link_libraries(swg_host_val PRIVATE -Wl,--whole-archive swg_coastal_val -Wl,--no-whole-archive)
target_link_libraries(swg_host_prod_val PRIVATE -Wl,--whole-archive swg_coastal_val_prod -Wl,--no-whole-archive)

# Oracle-fixture tools (run by scripts/gate_m1b_coastal.sh, not by ctest: the fixtures live under $SWG_DATA).
# coastal_points / coastal_lockstep: production objects (swgcore) plus the validation-only mutant executors (whole
# archive: the factories are weak). coastal_admit: release objects only (its release-isolation probes need the
# weak factories unresolved).
foreach(t coastal_points coastal_lockstep coastal_admit)
  add_executable(${t} tests/m1b_coastal/${t}.cpp)
  target_compile_options(${t} PRIVATE ${SWG_CXX_FLAGS})
  if(t STREQUAL "coastal_admit")
    target_link_libraries(${t} PRIVATE swgcore)
  else()
    target_link_libraries(${t} PRIVATE -Wl,--whole-archive swg_coastal_val -Wl,--no-whole-archive swgcore)
  endif()
  set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CXX)
endforeach()
