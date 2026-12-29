# Computoryta 테스트 — 실행 파일마다 하나의 CTest 항목. 모든 케이스를 건너뛰면 종료 코드 77 → CTest 에 "Skipped" 로 보인다.

function(computoryta_test name)
    add_executable(${name} ${name}.cpp TestFramework.hpp)
    target_link_libraries(${name} PRIVATE Computoryta::Static computoryta_warnings)
    if(MSVC)
        target_compile_options(${name} PRIVATE /bigobj)
    endif()
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS "unit")
endfunction()

computoryta_test(test_core)
computoryta_test(test_cpu)
computoryta_test(test_simd)
computoryta_test(test_graph)
computoryta_test(test_v0_2)
computoryta_test(test_gpu)
set_tests_properties(test_gpu PROPERTIES LABELS "gpu;hardware")

# 같은 SIMD 테스트를 스칼라 백엔드 강제로 한 번 더 (환경 변수 경로 검증)
add_test(NAME test_simd_forced_scalar COMMAND test_simd)
set_tests_properties(test_simd_forced_scalar PROPERTIES ENVIRONMENT "COMPUTORYTA_SIMD=scalar" SKIP_RETURN_CODE 77 LABELS "unit")

if(COMPUTORYTA_ENABLE_D3D12)
    # WARP (소프트웨어 D3D12) — GPU 가 없는 CI 에서도 D3D12 코드 경로를 실제로 실행한다
    add_test(NAME test_gpu_warp COMMAND test_gpu --software)
    set_tests_properties(test_gpu_warp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900 LABELS "gpu;software")
endif()

if(COMPUTORYTA_ENABLE_C_API)
    enable_language(C)
    add_executable(test_c_api test_c_api.c)
    target_link_libraries(test_c_api PRIVATE Computoryta::C)
    set_target_properties(test_c_api PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
    target_compile_definitions(test_c_api PRIVATE COMPUTORYTA_TEST_PROFILING=${COMPUTORYTA_PROFILING_ENABLED})
    if(COMPUTORYTA_ENABLE_SANITIZERS)
        # UBSan 의 C++ 런타임 (vptr 검사) 은 clang++ 로 링크해야 들어온다
        set_target_properties(test_c_api PROPERTIES LINKER_LANGUAGE CXX)
    endif()
    add_test(NAME test_c_api COMMAND test_c_api)
    set_tests_properties(test_c_api PROPERTIES LABELS "unit;c-abi")
endif()
