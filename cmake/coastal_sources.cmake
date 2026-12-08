# Lane m1b-coastal-core: coastal slice sources (SBOT IBOT=1, SSURF/FRABRE ISURF=1, SWSNL2 IQUAD=2, PHILIM,
# ADDDIS, SWSTPC) of swgcore and swgcore_prod. Strict FP on the host tables (FAC4WW/SBOT) in both profiles.
list(APPEND SWG_SOURCES src/point/coastal_case.cpp src/point/coastal_exec_cpu.cpp)
if(SWG_CUDA)
  list(APPEND SWG_SOURCES src/point/coastal_exec_cuda.cu)
endif()
set_source_files_properties(src/point/coastal_case.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
