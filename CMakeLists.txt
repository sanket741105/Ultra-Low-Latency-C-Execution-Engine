cmake_minimum_required(VERSION 3.20)
project(hft_low_latency_cpp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(hft_core INTERFACE)
target_include_directories(hft_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(hft_core INTERFACE
        -O3
        -mavx2
        -mfma
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wconversion
        -Wsign-conversion
    )
elseif(MSVC)
    target_compile_options(hft_core INTERFACE /O2 /arch:AVX2 /W4)
endif()

find_package(Threads REQUIRED)
target_link_libraries(hft_core INTERFACE Threads::Threads)

add_executable(hft_bench src/main.cpp)
target_link_libraries(hft_bench PRIVATE hft_core)

enable_testing()
add_executable(hft_tests tests/test_suite.cpp)
target_link_libraries(hft_tests PRIVATE hft_core)
add_test(NAME hft_unit_tests COMMAND hft_tests)
