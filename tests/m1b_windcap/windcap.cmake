# lane m1b-wind-cap-sph: wind (SWIND5 + PRECOR/WNDPAR), whitecapping (SWCAP IWCAP=7), spherical CCM, ADDDIS.
# Strict (swgcore flags) and prod (swgcore_prod flags) slice libraries + the V0/V2 tools (run by
# scripts/gate_m1b_windcap.sh; fixtures under $SWG_DATA/m1b-wind-cap-sph). Included by one line in CMakeLists.txt.
set(SWG_WC_SOURCES src/point/windcap_case.cpp src/point/windcap_exec_cpu.cpp)
if(SWG_CUDA)
  list(APPEND SWG_WC_SOURCES src/point/windcap_exec_cuda.cu)
endif()

add_library(swgwindcap STATIC ${SWG_WC_SOURCES})
target_compile_options(swgwindcap PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS}> $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS}>)
target_link_libraries(swgwindcap PUBLIC swgcore)

add_library(swgwindcap_prod STATIC ${SWG_WC_SOURCES})
target_compile_options(swgwindcap_prod PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${SWG_CXX_FLAGS_PROD}> $<$<COMPILE_LANGUAGE:CUDA>:${SWG_CUDA_FLAGS_PROD}>)
target_link_libraries(swgwindcap_prod PUBLIC swgcore_prod)

foreach(t wc_points wc_lockstep wc_admit)
  if(EXISTS ${CMAKE_SOURCE_DIR}/tests/m1b_windcap/${t}.cpp)
    add_executable(${t} tests/m1b_windcap/${t}.cpp)
    target_compile_options(${t} PRIVATE ${SWG_CXX_FLAGS})
    target_link_libraries(${t} PRIVATE swgwindcap)
    set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CXX)
    add_executable(${t}_prod tests/m1b_windcap/${t}.cpp)
    target_compile_options(${t}_prod PRIVATE ${SWG_CXX_FLAGS_PROD})
    target_link_libraries(${t}_prod PRIVATE swgwindcap_prod)
    set_target_properties(${t}_prod PROPERTIES LINKER_LANGUAGE CXX)
  endif()
endforeach()
