# 설치 규칙 · CMake 패키지 (find_package(Computoryta CONFIG)).
#
#   <prefix>/include/computoryta/...               공개 헤더 (+ 생성된 core/Version.hpp · core/Config.hpp) · C ABI 헤더
#   <prefix>/lib/computoryta[d].lib|.a              정적 C++ 라이브러리
#   <prefix>/bin|lib/computoryta_shared[d].*        공유 C++ 라이브러리 (+ Windows import library)
#   <prefix>/bin|lib/computoryta_c[d].*             C ABI 공유 라이브러리
#   <prefix>/lib/cmake/Computoryta/                 ComputorytaConfig · ConfigVersion · Targets(-<config>)
#   <prefix>/share/computoryta/shaders/             내장 커널 바이트코드 (DXIL/DXBC — 라이브러리에 이미 들어 있다, 참고 · 검사용)
#   <prefix>/share/doc/Computoryta/                 LICENSE · README · CHANGELOG · ROADMAP · docs · dependencies.json
#
# Debug · Release 를 같은 접두에 차례로 설치하면 한 패키지에 두 구성이 함께 들어간다 (Debug 는 접미사 d).

set(COMPUTORYTA_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/Computoryta" CACHE STRING "Install dir for CMake package files")

install(TARGETS ${COMPUTORYTA_LIBRARY_TARGETS}
    EXPORT ComputorytaTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Development
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Runtime
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/computoryta" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT Development
    FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h")
install(FILES "${COMPUTORYTA_GENERATED_INCLUDE_DIR}/computoryta/core/Version.hpp" "${COMPUTORYTA_GENERATED_INCLUDE_DIR}/computoryta/core/Config.hpp"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/computoryta/core COMPONENT Development)

if(MSVC)
    # 정적 라이브러리의 컴파일 PDB (Debug) — 다중 구성 생성기는 pdb/<구성>/ 아래에 둔다
    get_property(_cpty_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_cpty_multi)
        set(_cpty_pdb_dir "${PROJECT_BINARY_DIR}/pdb/$<CONFIG>")
    else()
        set(_cpty_pdb_dir "${PROJECT_BINARY_DIR}/pdb")
    endif()
    if(TARGET computoryta)
        install(FILES "${_cpty_pdb_dir}/computorytad.pdb" DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Development
            CONFIGURATIONS Debug OPTIONAL)
    endif()
    foreach(t IN LISTS COMPUTORYTA_LIBRARY_TARGETS)
        get_target_property(_type ${t} TYPE)
        if(_type STREQUAL "SHARED_LIBRARY")
            install(FILES "$<TARGET_PDB_FILE:${t}>" DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Development
                CONFIGURATIONS Debug RelWithDebInfo OPTIONAL)
        endif()
    endforeach()
endif()

if(COMPUTORYTA_SHADER_BINARIES)
    install(FILES ${COMPUTORYTA_SHADER_BINARIES} DESTINATION ${CMAKE_INSTALL_DATADIR}/computoryta/shaders COMPONENT Runtime)
    install(DIRECTORY "${PROJECT_SOURCE_DIR}/src/backends/d3d12/shaders/" DESTINATION ${CMAKE_INSTALL_DATADIR}/computoryta/shaders/hlsl
        COMPONENT Development FILES_MATCHING PATTERN "*.hlsl")
endif()

install(EXPORT ComputorytaTargets NAMESPACE Computoryta:: DESTINATION ${COMPUTORYTA_INSTALL_CMAKEDIR} COMPONENT Development)

# 실제로 연결한 Axiontela 버전 (SOURCE 모드에서는 체크아웃 버전이 잠금 파일과 다를 수 있다)
if(AXIONTELA_RESOLVED_VERSION)
    set(COMPUTORYTA_AXIONTELA_VERSION "${AXIONTELA_RESOLVED_VERSION}")
else()
    file(READ "${PROJECT_SOURCE_DIR}/axiontela.lock.json" _lock)
    string(JSON COMPUTORYTA_AXIONTELA_VERSION GET "${_lock}" sdks Axiontela version)
endif()
set(COMPUTORYTA_PACKAGE_BACKENDS "${COMPUTORYTA_BACKENDS}")
set(COMPUTORYTA_PACKAGE_HAS_SHARED ${COMPUTORYTA_BUILD_SHARED})
set(COMPUTORYTA_PACKAGE_HAS_STATIC ${COMPUTORYTA_BUILD_STATIC})
set(COMPUTORYTA_PACKAGE_HAS_C ${COMPUTORYTA_ENABLE_C_API})

configure_package_config_file("${PROJECT_SOURCE_DIR}/cmake/ComputorytaConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/ComputorytaConfig.cmake"
    INSTALL_DESTINATION ${COMPUTORYTA_INSTALL_CMAKEDIR})
# 0.x: 마이너가 같아야 호환 (0.1 ↔ 0.2 는 API · ABI 가 바뀔 수 있다). 1.0 이후 SameMajorVersion
write_basic_package_version_file("${PROJECT_BINARY_DIR}/ComputorytaConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES "${PROJECT_BINARY_DIR}/ComputorytaConfig.cmake" "${PROJECT_BINARY_DIR}/ComputorytaConfigVersion.cmake"
    DESTINATION ${COMPUTORYTA_INSTALL_CMAKEDIR} COMPONENT Development)

string(TIMESTAMP _cpty_date "%Y-%m-%d" UTC)
set(COMPUTORYTA_DEPENDENCY_MANIFEST "{
  \"name\": \"Computoryta\",
  \"version\": \"${PROJECT_VERSION}\",
  \"abi\": { \"cxxNamespace\": \"computoryta::abi_v${PROJECT_VERSION_MAJOR}_${PROJECT_VERSION_MINOR}\", \"cAbi\": 1 },
  \"backends\": \"${COMPUTORYTA_BACKENDS}\",
  \"simd\": \"${COMPUTORYTA_SIMD_PATHS}\",
  \"shaders\": \"${COMPUTORYTA_SHADER_COMPILER_STATUS}\",
  \"profiling\": \"${COMPUTORYTA_ENABLE_PROFILING}\",
  \"compiler\": \"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\",
  \"system\": \"${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}\",
  \"gitCommit\": \"${COMPUTORYTA_GIT_COMMIT}\",
  \"generated\": \"${_cpty_date}\",
  \"dependencies\": [
    { \"name\": \"Axiontela\", \"version\": \"${COMPUTORYTA_AXIONTELA_VERSION}\", \"components\": [\"Base\", \"Task\", \"System\"], \"linkage\": \"static, private (needed only by consumers of Computoryta::Static)\" },
    { \"name\": \"Threads\", \"version\": \"system\" },
    { \"name\": \"d3d12 / dxgi\", \"version\": \"Windows system libraries\", \"note\": \"D3D12 backend only\" },
    { \"name\": \"d3dcompiler_47.dll\", \"version\": \"Windows system\", \"note\": \"optional, loaded at runtime for ShaderFormat::Hlsl\" }
  ]
}
")
file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/dependencies.json" CONTENT "${COMPUTORYTA_DEPENDENCY_MANIFEST}")
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE" "${PROJECT_BINARY_DIR}/dependencies.json" "${PROJECT_SOURCE_DIR}/VERSION"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/Computoryta COMPONENT Development)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/docs/" DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/Computoryta/docs COMPONENT Development OPTIONAL)
foreach(f README.md CHANGELOG.md ROADMAP.md)
    if(EXISTS "${PROJECT_SOURCE_DIR}/${f}")
        install(FILES "${PROJECT_SOURCE_DIR}/${f}" DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/Computoryta COMPONENT Development)
    endif()
endforeach()
