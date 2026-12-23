# 설치된 Computoryta 패키지만 보고 빌드되는 독립 소비자 (소스 트리를 보지 않는다) — tools/test_consumer.cmake
cmake_minimum_required(VERSION 3.28)
project(ComputorytaConsumer LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Computoryta 0.1 CONFIG REQUIRED)
message(STATUS "Computoryta ${Computoryta_VERSION}: backends=${Computoryta_BACKENDS} shared=${Computoryta_HAS_SHARED} static-usable=${Computoryta_STATIC_USABLE} C=${Computoryta_HAS_C}")

enable_testing()
add_executable(consumer_cpp main.cpp)
target_link_libraries(consumer_cpp PRIVATE Computoryta::Computoryta)
add_test(NAME consumer_cpp COMMAND consumer_cpp)

if(Computoryta_STATIC_USABLE)
    add_executable(consumer_static main.cpp)
    target_link_libraries(consumer_static PRIVATE Computoryta::Static)
    add_test(NAME consumer_static COMMAND consumer_static)
endif()
if(Computoryta_HAS_C)
    add_executable(consumer_c main.c)
    target_link_libraries(consumer_c PRIVATE Computoryta::C)
    add_test(NAME consumer_c COMMAND consumer_c)
endif()

# Windows: 설치된 DLL 을 실행 파일 옆으로 (PATH 를 건드리지 않는다)
if(WIN32)
    foreach(t consumer_cpp consumer_c) # consumer_static 는 DLL 이 없다 (빈 목록이면 copy_if_different 가 실패한다)
        if(TARGET ${t} AND NOT (t STREQUAL "consumer_cpp" AND NOT Computoryta_HAS_SHARED))
            add_custom_command(TARGET ${t} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:${t}> $<TARGET_FILE_DIR:${t}>
                COMMAND_EXPAND_LISTS)
        endif()
    endforeach()
endif()
