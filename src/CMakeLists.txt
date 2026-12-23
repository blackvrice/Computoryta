# Computoryta 라이브러리 타깃 · 소스 · 백엔드 · 내장 셰이더

set(COMPUTORYTA_CORE_SOURCES
    core/BuiltinKernels.cpp
    core/CommandList.cpp
    core/Context.cpp
    core/Device.cpp
    core/Queue.cpp
    core/Synchronization.cpp
    backends/cpu/CpuBackend.cpp
    cpu/CpuExecutor.cpp
    memory/ComputeMemory.cpp
    profiling/ComputeProfiler.cpp
    ops/ExecutionPolicy.cpp
    ops/ComputeOps.cpp
    graph/ComputeGraph.cpp
    gpu/GpuInfo.cpp
    simd/SimdDispatch.cpp
    simd/SimdOps.cpp
    simd/SimdScalar.cpp
)

set(COMPUTORYTA_SIMD_DEFINES "")
foreach(isa sse2 sse41 avx avx2 avx512 neon)
    string(TOUPPER ${isa} ISA)
    if(isa IN_LIST COMPUTORYTA_SIMD_PATHS)
        if(isa STREQUAL "sse2")
            set(file simd/SimdSse2.cpp)
        elseif(isa STREQUAL "sse41")
            set(file simd/SimdSse41.cpp)
        elseif(isa STREQUAL "avx")
            set(file simd/SimdAvx.cpp)
        elseif(isa STREQUAL "avx2")
            set(file simd/SimdAvx2.cpp)
        elseif(isa STREQUAL "avx512")
            set(file simd/SimdAvx512.cpp)
        else()
            set(file simd/SimdNeon.cpp)
        endif()
        list(APPEND COMPUTORYTA_CORE_SOURCES ${file})
        computoryta_simd_source(${file} ${isa})
        list(APPEND COMPUTORYTA_SIMD_DEFINES COMPUTORYTA_SIMD_${ISA}=1)
    else()
        list(APPEND COMPUTORYTA_SIMD_DEFINES COMPUTORYTA_SIMD_${ISA}=0)
    endif()
endforeach()
computoryta_simd_source(simd/SimdScalar.cpp scalar)

set(COMPUTORYTA_BACKENDS CPU)
set(COMPUTORYTA_SHADER_COMPILER_STATUS "n/a")
set(COMPUTORYTA_D3D12_DEFINES "")
set(COMPUTORYTA_SHADER_OUTPUTS "")

# --- D3D12 백엔드 + 내장 셰이더 (빌드 시 dxc → DXIL, 없으면 fxc → DXBC) ----------------
if(COMPUTORYTA_ENABLE_D3D12)
    list(APPEND COMPUTORYTA_BACKENDS D3D12)
    list(APPEND COMPUTORYTA_CORE_SOURCES backends/d3d12/D3D12Backend.cpp backends/d3d12/D3D12Shaders.cpp)

    set(_sdk_hints "")
    if(DEFINED ENV{WindowsSdkVerBinPath})
        list(APPEND _sdk_hints "$ENV{WindowsSdkVerBinPath}/x64")
    endif()
    set(_pf86 "ProgramFiles(x86)")
    file(GLOB _sdk_bins LIST_DIRECTORIES true "$ENV{${_pf86}}/Windows Kits/10/bin/10.*/x64")
    list(SORT _sdk_bins COMPARE NATURAL ORDER DESCENDING)
    list(APPEND _sdk_hints ${_sdk_bins})
    find_program(COMPUTORYTA_DXC dxc HINTS ${_sdk_hints} NO_CACHE)
    find_program(COMPUTORYTA_FXC fxc HINTS ${_sdk_hints} NO_CACHE)

    set(_shader_dir "${CMAKE_CURRENT_SOURCE_DIR}/backends/d3d12/shaders")
    set(_gen_dir "${PROJECT_BINARY_DIR}/generated/shaders")
    file(MAKE_DIRECTORY "${_gen_dir}")
    set(_shaders fill_u32 vector_add_f32 vector_mul_f32 saxpy_f32 matmul_f32 reduce_sum_f32 conv3x3_f32)
    set(_format 0)
    if(COMPUTORYTA_DXC)
        get_filename_component(_dxc_dir "${COMPUTORYTA_DXC}" DIRECTORY)
        if(EXISTS "${_dxc_dir}/dxil.dll")
            set(_format 1) # DXIL (서명은 dxc 가 dxil.dll 로)
        endif()
    endif()
    if(_format EQUAL 0 AND COMPUTORYTA_FXC)
        set(_format 2) # DXBC (Shader Model 5.1)
    endif()

    if(_format EQUAL 0)
        set(COMPUTORYTA_SHADER_COMPILER_STATUS "none found — built-in GPU kernels unavailable (custom DXIL/DXBC kernels still work)")
        list(APPEND COMPUTORYTA_D3D12_DEFINES COMPUTORYTA_D3D12_BUILTIN_FORMAT=0)
    else()
        foreach(s IN LISTS _shaders)
            set(_src "${_shader_dir}/${s}.hlsl")
            set(_hdr "${_gen_dir}/${s}.h")
            if(_format EQUAL 1)
                set(_bin "${_gen_dir}/${s}.dxil")
                set(_cmd "${COMPUTORYTA_DXC}" -nologo -T cs_6_0 -E main -O3 -Qstrip_debug -Qstrip_reflect -Fo "${_bin}" -Fh "${_hdr}" -Vn "g_${s}" "${_src}")
            else()
                set(_bin "${_gen_dir}/${s}.dxbc")
                set(_cmd "${COMPUTORYTA_FXC}" /nologo /T cs_5_1 /E main /O3 /Fo "${_bin}" /Fh "${_hdr}" /Vn "g_${s}" "${_src}")
            endif()
            add_custom_command(OUTPUT "${_hdr}" "${_bin}" COMMAND ${_cmd} DEPENDS "${_src}" COMMENT "HLSL ${s}" VERBATIM)
            list(APPEND COMPUTORYTA_SHADER_OUTPUTS "${_hdr}")
            list(APPEND COMPUTORYTA_SHADER_BINARIES "${_bin}")
        endforeach()
        if(_format EQUAL 1)
            set(COMPUTORYTA_SHADER_COMPILER_STATUS "DXIL via ${COMPUTORYTA_DXC}")
        else()
            set(COMPUTORYTA_SHADER_COMPILER_STATUS "DXBC via ${COMPUTORYTA_FXC}")
        endif()
        list(APPEND COMPUTORYTA_D3D12_DEFINES COMPUTORYTA_D3D12_BUILTIN_FORMAT=${_format})
        add_custom_target(computoryta_shaders DEPENDS ${COMPUTORYTA_SHADER_OUTPUTS})
    endif()
    if(COMPUTORYTA_ENABLE_RUNTIME_SHADER_COMPILER)
        list(APPEND COMPUTORYTA_D3D12_DEFINES COMPUTORYTA_RUNTIME_SHADER_COMPILER=1)
    else()
        list(APPEND COMPUTORYTA_D3D12_DEFINES COMPUTORYTA_RUNTIME_SHADER_COMPILER=0)
    endif()
endif()
set(COMPUTORYTA_BACKENDS "${COMPUTORYTA_BACKENDS}" PARENT_SCOPE)
set(COMPUTORYTA_SHADER_COMPILER_STATUS "${COMPUTORYTA_SHADER_COMPILER_STATUS}" PARENT_SCOPE)
set(COMPUTORYTA_SHADER_BINARIES "${COMPUTORYTA_SHADER_BINARIES}" PARENT_SCOPE)

# 한 소스 목록으로 정적 · 공유 타깃을 만든다
function(computoryta_configure_library target)
    target_include_directories(${target}
        PUBLIC
            "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
            "$<BUILD_INTERFACE:${COMPUTORYTA_GENERATED_INCLUDE_DIR}>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
        PRIVATE
            "${PROJECT_SOURCE_DIR}/src"
            "${PROJECT_BINARY_DIR}/generated/shaders")
    target_compile_features(${target} PUBLIC cxx_std_23)
    # 공개 헤더 주석이 UTF-8 (한국어) — MSVC 는 시스템 코드 페이지 (예: 949) 로 읽으면 줄이 깨지므로 소비자에게도 /utf-8 을 전한다
    target_compile_options(${target} PUBLIC "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/utf-8>" "$<$<COMPILE_LANG_AND_ID:C,MSVC>:/utf-8>")
    # Strict 수치 모드: GCC (특히 ARM64 기본값) · Clang 이 a*b+c 를 FMA 로 축약하지 않게 한다 (docs/NUMERICS.md §5)
    #   ($<CXX_COMPILER_FRONTEND_VARIANT> 생성식은 CMake 3.30+ — 최소 버전 3.28 을 위해 configure 시점 변수를 쓴다)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            target_compile_options(${target} PRIVATE /clang:-ffp-contract=off)
        else()
            target_compile_options(${target} PRIVATE -ffp-contract=off)
        endif()
    endif()
    target_compile_definitions(${target} PRIVATE ${COMPUTORYTA_SIMD_DEFINES} ${COMPUTORYTA_D3D12_DEFINES})
    target_link_libraries(${target}
        PUBLIC Threads::Threads
        PRIVATE Axiontela::Task Axiontela::System Axiontela::Base "$<BUILD_INTERFACE:computoryta_warnings>")
    if(COMPUTORYTA_ENABLE_D3D12)
        target_link_libraries(${target} PRIVATE d3d12 dxgi)
        if(TARGET computoryta_shaders)
            add_dependencies(${target} computoryta_shaders)
        endif()
        target_compile_definitions(${target} PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
    endif()
    set_target_properties(${target} PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
        COMPILE_PDB_NAME "${target}"
        COMPILE_PDB_NAME_DEBUG "${target}d"
        COMPILE_PDB_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/pdb")
endfunction()

set(COMPUTORYTA_LIBRARY_TARGETS "")
if(COMPUTORYTA_BUILD_STATIC)
    add_library(computoryta STATIC ${COMPUTORYTA_CORE_SOURCES})
    computoryta_configure_library(computoryta)
    # C ABI 공유 라이브러리가 정적 라이브러리를 포함하므로 PIC
    set_target_properties(computoryta PROPERTIES EXPORT_NAME Static OUTPUT_NAME computoryta POSITION_INDEPENDENT_CODE ON)
    add_library(Computoryta::Static ALIAS computoryta)
    list(APPEND COMPUTORYTA_LIBRARY_TARGETS computoryta)
endif()
if(COMPUTORYTA_BUILD_SHARED)
    add_library(computoryta_shared SHARED ${COMPUTORYTA_CORE_SOURCES})
    computoryta_configure_library(computoryta_shared)
    # 공개 헤더에 export 매크로가 없다 (Axiontela · Kinetoryta 와 같은 방식) — Windows 는 모든 심볼을 내보낸다.
    set_target_properties(computoryta_shared PROPERTIES EXPORT_NAME Shared OUTPUT_NAME computoryta_shared WINDOWS_EXPORT_ALL_SYMBOLS ON)
    add_library(Computoryta::Shared ALIAS computoryta_shared)
    list(APPEND COMPUTORYTA_LIBRARY_TARGETS computoryta_shared)
endif()

add_library(computoryta_default INTERFACE)
if(COMPUTORYTA_BUILD_SHARED)
    target_link_libraries(computoryta_default INTERFACE computoryta_shared)
else()
    target_link_libraries(computoryta_default INTERFACE computoryta)
endif()
set_target_properties(computoryta_default PROPERTIES EXPORT_NAME Computoryta)
add_library(Computoryta::Computoryta ALIAS computoryta_default)
list(APPEND COMPUTORYTA_LIBRARY_TARGETS computoryta_default)

if(COMPUTORYTA_ENABLE_C_API)
    add_library(computoryta_c SHARED c_api/CApi.cpp)
    target_include_directories(computoryta_c PUBLIC
        "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${COMPUTORYTA_GENERATED_INCLUDE_DIR}>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
    target_compile_definitions(computoryta_c PRIVATE CPTY_BUILDING_LIBRARY=1)
    target_compile_options(computoryta_c INTERFACE "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/utf-8>" "$<$<COMPILE_LANG_AND_ID:C,MSVC>:/utf-8>")
    target_link_libraries(computoryta_c PRIVATE computoryta "$<BUILD_INTERFACE:computoryta_warnings>")
    set_target_properties(computoryta_c PROPERTIES EXPORT_NAME C VERSION ${PROJECT_VERSION} SOVERSION 0
        C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    add_library(Computoryta::C ALIAS computoryta_c)
    list(APPEND COMPUTORYTA_LIBRARY_TARGETS computoryta_c)
endif()
set(COMPUTORYTA_LIBRARY_TARGETS "${COMPUTORYTA_LIBRARY_TARGETS}" PARENT_SCOPE)
