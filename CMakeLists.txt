cmake_minimum_required(VERSION 3.20)
project(qmc_suite VERSION 1.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# Build flags: -O3 plus a CPU target. QMC_ARCH=auto (default) uses -march=x86-64-v3 (AVX2, FMA; the flags every
# validation of this code ran with) when the build machine is an x86-64 CPU that has it, and the compiler's default
# target otherwise (ARM, older x86), so a plain install runs where it was built. QMC_ARCH=none forces the compiler
# default (portable binaries, e.g. wheels for other machines); QMC_ARCH=<cpu> or QMC_NATIVE=ON (-march=native) pick a
# target; QMC_LTO=ON adds link-time optimization. Every binary records its flags (`--version`, manifest.json).
# Output is bit-for-bit reproducible for a given compiler and flags; another target may round differently (fused
# multiply-add), which changes Monte Carlo trajectories but not their statistics.
set(QMC_ARCH "auto" CACHE STRING "-march: auto | none | <cpu> (e.g. x86-64-v3)")
option(QMC_NATIVE "compile for this machine's CPU (-march=native)" OFF)
option(QMC_LTO "link-time optimization" OFF)
option(QMC_PYTHON "build the nanobind module" ON)
option(QMC_TESTS "build the C++ tests" ON)
set(QMC_ARCH_USED "")
if(QMC_NATIVE)
  set(QMC_ARCH_USED "native")
elseif(QMC_ARCH STREQUAL "auto")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT CMAKE_CROSSCOMPILING)
    include(CheckCXXSourceRuns)
    set(CMAKE_REQUIRED_FLAGS "-march=x86-64-v3")
    check_cxx_source_runs("int main() { __builtin_cpu_init(); return __builtin_cpu_supports(\"avx2\") && __builtin_cpu_supports(\"fma\") && __builtin_cpu_supports(\"bmi2\") ? 0 : 1; }" QMC_HAVE_X86_64_V3)
    unset(CMAKE_REQUIRED_FLAGS)
    if(QMC_HAVE_X86_64_V3)
      set(QMC_ARCH_USED "x86-64-v3")
    endif()
  endif()
elseif(NOT QMC_ARCH STREQUAL "none" AND NOT QMC_ARCH STREQUAL "")
  set(QMC_ARCH_USED "${QMC_ARCH}")
endif()
set(QMC_FLAGS_STR "-O3")
if(QMC_ARCH_USED)
  string(APPEND QMC_FLAGS_STR " -march=${QMC_ARCH_USED}")
endif()
message(STATUS "qmc_suite flags: ${QMC_FLAGS_STR}")
if(QMC_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT QMC_IPO_OK OUTPUT QMC_IPO_MSG)
  if(QMC_IPO_OK)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    string(APPEND QMC_FLAGS_STR " -flto")
  else()
    message(WARNING "QMC_LTO: not supported here (${QMC_IPO_MSG})")
  endif()
endif()
separate_arguments(QMC_FLAGS_LIST UNIX_COMMAND "${QMC_FLAGS_STR}")
list(REMOVE_ITEM QMC_FLAGS_LIST "-flto")
add_compile_options(${QMC_FLAGS_LIST} -Wall -Wextra)

set(GEN ${CMAKE_BINARY_DIR}/generated)
add_custom_target(build_info ALL
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${GEN}/qmc/build_info.h -DVERSION=${PROJECT_VERSION}
          "-DCOMPILER=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}" "-DFLAGS=${QMC_FLAGS_STR}"
          -P ${CMAKE_SOURCE_DIR}/cmake/build_info.cmake
  BYPRODUCTS ${GEN}/qmc/build_info.h)

add_library(qmc STATIC core/src/lattice.cpp core/src/sse_core.cpp core/src/sse_ising.cpp core/src/sse_xxz.cpp core/src/sse_general.cpp core/src/worm.cpp)
target_include_directories(qmc PUBLIC core/include ${GEN})
set_target_properties(qmc PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_dependencies(qmc build_info)

add_executable(qmc-ice apps/qmc_ice.cpp)
target_link_libraries(qmc-ice PRIVATE qmc)

add_executable(qmc-tfim apps/qmc_tfim.cpp)
target_link_libraries(qmc-tfim PRIVATE qmc)
add_executable(qmc-sse apps/qmc_sse.cpp)
target_link_libraries(qmc-sse PRIVATE qmc)
add_executable(qmc-worm apps/qmc_worm.cpp)
target_link_libraries(qmc-worm PRIVATE qmc)
add_executable(qmc-gsse apps/qmc_gsse.cpp)
target_link_libraries(qmc-gsse PRIVATE qmc)
find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(qmc-tfim PRIVATE OpenMP::OpenMP_CXX)   # replicas in parallel (threads=); bit-identical for any count
  target_link_libraries(qmc-sse PRIVATE OpenMP::OpenMP_CXX)    # temperatures in parallel; bit-identical for any count
  target_link_libraries(qmc-worm PRIVATE OpenMP::OpenMP_CXX)   # temperatures / replicas in parallel; bit-identical for any count
  target_link_libraries(qmc-gsse PRIVATE OpenMP::OpenMP_CXX)   # temperatures in parallel; bit-identical for any count
endif()

if(QMC_TESTS)
  enable_testing()
  add_executable(test_core tests/cpp/test_core.cpp)
  target_link_libraries(test_core PRIVATE qmc)
  add_test(NAME test_core COMMAND test_core)
endif()

if(QMC_PYTHON)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core bindings/core.cpp)
  target_link_libraries(_core PRIVATE qmc)
  if(SKBUILD)
    install(TARGETS _core LIBRARY DESTINATION qmc_suite)
    install(TARGETS qmc-ice qmc-tfim qmc-sse qmc-worm qmc-gsse RUNTIME DESTINATION ${SKBUILD_SCRIPTS_DIR})   # on PATH
  else()
    set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python/qmc_suite)
  endif()
endif()
