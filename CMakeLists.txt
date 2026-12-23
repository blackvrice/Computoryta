cmake_minimum_required(VERSION 3.28)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" _computoryta_version LIMIT_COUNT 1)
project(Computoryta VERSION ${_computoryta_version} DESCRIPTION "Cross-platform general-purpose high-performance compute SDK" LANGUAGES CXX)

# Computoryta — 독립 C++23 범용 연산 SDK. docs/ARCHITECTURE.md
#
# 타깃
#   Computoryta::Static       정적 C++ 라이브러리 (computoryta)
#   Computoryta::Shared       공유 C++ 라이브러리 (computoryta_shared) — 같은 툴체인 소비자용
#   Computoryta::Computoryta  Shared 가 켜져 있으면 Shared, 아니면 Static
#   Computoryta::C            C ABI 공유 라이브러리 (computoryta_c, cpty_*) — 안정 ABI, 다른 언어 FFI 용
#
# Axiontela 는 필수 의존성 (Task · System, 비공개 링크) — cmake/AxiontelaDependency.cmake (PACKAGE 기본 · SYSTEM · SOURCE).

set(COMPUTORYTA_IS_TOP_LEVEL ${PROJECT_IS_TOP_LEVEL})
option(COMPUTORYTA_BUILD_STATIC "Build the static C++ library" ON)
option(COMPUTORYTA_BUILD_SHARED "Build the shared C++ library" ON)
option(COMPUTORYTA_ENABLE_C_API "Build the C ABI shared library (computoryta_c)" ON)
option(COMPUTORYTA_BUILD_TESTS "Build tests" ${COMPUTORYTA_IS_TOP_LEVEL})
option(COMPUTORYTA_BUILD_EXAMPLES "Build examples" ${COMPUTORYTA_IS_TOP_LEVEL})
option(COMPUTORYTA_BUILD_BENCHMARKS "Build benchmarks" ${COMPUTORYTA_IS_TOP_LEVEL})
option(COMPUTORYTA_ENABLE_CPU "CPU backend (always built — the option exists for symmetry and must stay ON)" ON)
option(COMPUTORYTA_ENABLE_SIMD "Build SIMD kernels beyond scalar (runtime dispatch)" ON)
option(COMPUTORYTA_ENABLE_D3D12 "Direct3D 12 compute backend (Windows)" ${WIN32})
option(COMPUTORYTA_ENABLE_VULKAN "Vulkan compute backend (not implemented in 0.1.0)" OFF)
option(COMPUTORYTA_ENABLE_METAL "Metal compute backend (not implemented in 0.1.0)" OFF)
option(COMPUTORYTA_ENABLE_PROFILING "Submission timings and GPU timestamps" ON)
option(COMPUTORYTA_ENABLE_RUNTIME_SHADER_COMPILER "Allow ShaderFormat::Hlsl via d3dcompiler_47 (loaded at runtime)" ON)
option(COMPUTORYTA_INSTALL "Generate install rules" ON)
option(COMPUTORYTA_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
option(COMPUTORYTA_ENABLE_SANITIZERS "ASan (+UBSan on GCC/Clang)" OFF)
option(COMPUTORYTA_ENABLE_TSAN "ThreadSanitizer (GCC/Clang)" OFF)
set(COMPUTORYTA_AXIONTELA_MODE "PACKAGE" CACHE STRING "Axiontela dependency mode: PACKAGE | SYSTEM | SOURCE")
set_property(CACHE COMPUTORYTA_AXIONTELA_MODE PROPERTY STRINGS PACKAGE SYSTEM SOURCE)
set(COMPUTORYTA_AXIONTELA_SOURCE_DIR "${PROJECT_SOURCE_DIR}/../Axiontela" CACHE PATH "Axiontela checkout (SOURCE mode)")

if(NOT COMPUTORYTA_ENABLE_CPU)
    message(FATAL_ERROR "Computoryta: the CPU backend cannot be disabled (it is the fallback device)")
endif()
if(COMPUTORYTA_ENABLE_VULKAN)
    message(FATAL_ERROR "Computoryta 0.1.0: the Vulkan backend is not implemented yet (planned for 0.2.0) — leave COMPUTORYTA_ENABLE_VULKAN OFF")
endif()
if(COMPUTORYTA_ENABLE_METAL)
    message(FATAL_ERROR "Computoryta 0.1.0: the Metal backend is not implemented yet (planned for 0.2.0) — leave COMPUTORYTA_ENABLE_METAL OFF")
endif()
if(COMPUTORYTA_ENABLE_D3D12 AND NOT WIN32)
    message(STATUS "Computoryta: D3D12 is Windows-only — disabled")
    set(COMPUTORYTA_ENABLE_D3D12 OFF CACHE BOOL "" FORCE)
endif()
if(NOT COMPUTORYTA_BUILD_STATIC AND NOT COMPUTORYTA_BUILD_SHARED)
    message(FATAL_ERROR "Computoryta: enable COMPUTORYTA_BUILD_STATIC and/or COMPUTORYTA_BUILD_SHARED")
endif()
if(COMPUTORYTA_ENABLE_C_API AND NOT COMPUTORYTA_BUILD_STATIC)
    message(FATAL_ERROR "Computoryta: the C ABI library links the static C++ library — enable COMPUTORYTA_BUILD_STATIC")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(cmake/ComputorytaCompilerSettings.cmake)
include(cmake/AxiontelaDependency.cmake)

find_package(Threads REQUIRED)
axiontela_dependency(
    MODE ${COMPUTORYTA_AXIONTELA_MODE}
    LOCKFILE "${PROJECT_SOURCE_DIR}/axiontela.lock.json"
    SOURCE_DIR "${COMPUTORYTA_AXIONTELA_SOURCE_DIR}"
    COMPONENTS Base Task System)

# --- 생성 헤더 ---------------------------------------------------------------
set(COMPUTORYTA_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/generated/include")
if(NOT DEFINED COMPUTORYTA_GIT_COMMIT)
    find_package(Git QUIET)
    set(COMPUTORYTA_GIT_COMMIT "unknown")
    if(GIT_FOUND AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
        execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
            OUTPUT_VARIABLE COMPUTORYTA_GIT_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(NOT COMPUTORYTA_GIT_COMMIT)
            set(COMPUTORYTA_GIT_COMMIT "unknown")
        endif()
    endif()
endif()
set(COMPUTORYTA_PROFILING_ENABLED 0)
if(COMPUTORYTA_ENABLE_PROFILING)
    set(COMPUTORYTA_PROFILING_ENABLED 1)
endif()
set(COMPUTORYTA_HAS_D3D12 0)
if(COMPUTORYTA_ENABLE_D3D12)
    set(COMPUTORYTA_HAS_D3D12 1)
endif()
set(COMPUTORYTA_HAS_SIMD 0)
if(COMPUTORYTA_ENABLE_SIMD)
    set(COMPUTORYTA_HAS_SIMD 1)
endif()
configure_file(cmake/Version.hpp.in "${COMPUTORYTA_GENERATED_INCLUDE_DIR}/computoryta/core/Version.hpp" @ONLY)
configure_file(cmake/Config.hpp.in "${COMPUTORYTA_GENERATED_INCLUDE_DIR}/computoryta/core/Config.hpp" @ONLY)

# --- 라이브러리 ----------------------------------------------------------------
add_subdirectory(src)

message(STATUS "Computoryta ${PROJECT_VERSION}: backends = ${COMPUTORYTA_BACKENDS}; SIMD = ${COMPUTORYTA_SIMD_PATHS}; "
    "GPU shaders = ${COMPUTORYTA_SHADER_COMPILER_STATUS}; profiling = ${COMPUTORYTA_ENABLE_PROFILING}")

if(COMPUTORYTA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
if(COMPUTORYTA_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
if(COMPUTORYTA_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
if(COMPUTORYTA_INSTALL)
    include(cmake/ComputorytaInstall.cmake)
endif()
