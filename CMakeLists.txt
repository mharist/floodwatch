cmake_minimum_required(VERSION 3.18)
project(FloodWatch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FLOODWATCH_USE_FLOAT "Use single-precision float instead of double" OFF)
option(FLOODWATCH_ENABLE_CUDA "Enable CUDA backend if toolkit is available" ON)
option(FLOODWATCH_ENABLE_MPI "Enable MPI backend if MPI is available" ON)
option(FLOODWATCH_ENABLE_OPENMP "Enable OpenMP backend if supported" ON)
option(FLOODWATCH_BUILD_TESTS "Build C++ unit tests" ON)
option(FLOODWATCH_MARCH_NATIVE "Enable -march=native for Release CPU builds" OFF)

# Optimization flags
if(MSVC)
    add_compile_options(/O2)
else()
    add_compile_options(-O3 -Wall -Wextra -Wno-unused-parameter)
    if(FLOODWATCH_MARCH_NATIVE)
        add_compile_options(-march=native)
    endif()
endif()

# Feature detection: OpenMP
set(FW_HAS_OPENMP 0)
if(FLOODWATCH_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        set(FW_HAS_OPENMP 1)
        message(STATUS "FloodWatch: OpenMP enabled")
    else()
        message(STATUS "FloodWatch: OpenMP not found, serial fallback")
    endif()
endif()

# Feature detection: MPI
set(FW_HAS_MPI 0)
if(FLOODWATCH_ENABLE_MPI)
    find_package(MPI)
    if(MPI_CXX_FOUND)
        set(FW_HAS_MPI 1)
        message(STATUS "FloodWatch: MPI enabled (${MPI_CXX_LIBRARIES})")
    else()
        message(STATUS "FloodWatch: MPI not found, single-process build")
    endif()
endif()

# Feature detection: CUDA
set(FW_HAS_CUDA 0)
if(FLOODWATCH_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "native")
        endif()
        set(FW_HAS_CUDA 1)
        message(STATUS "FloodWatch: CUDA enabled (${CMAKE_CUDA_COMPILER})")
    else()
        message(STATUS "FloodWatch: CUDA compiler not found, building without CUDA")
    endif()
endif()

set(SOLVER_SOURCES
    solver/src/serial.cpp
    solver/src/openmp.cpp
    solver/src/mpi_decomp.cpp
    solver/src/rainfall_interp.cpp
    solver/src/risk.cpp
)

if(FW_HAS_CUDA)
    list(APPEND SOLVER_SOURCES
        solver/src/cuda_kernels.cu
        solver/src/cuda_halo.cu
    )
endif()

add_library(floodwatch_core STATIC ${SOLVER_SOURCES})
target_include_directories(floodwatch_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/solver/include)

target_compile_definitions(floodwatch_core PUBLIC
    FW_HAS_OPENMP=${FW_HAS_OPENMP}
    FW_HAS_MPI=${FW_HAS_MPI}
    FW_HAS_CUDA=${FW_HAS_CUDA}
)

if(FLOODWATCH_USE_FLOAT)
    target_compile_definitions(floodwatch_core PUBLIC FW_USE_FLOAT=1)
endif()

if(FW_HAS_OPENMP)
    target_link_libraries(floodwatch_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(FW_HAS_MPI)
    target_link_libraries(floodwatch_core PUBLIC MPI::MPI_CXX)
endif()

add_executable(floodwatch_solver solver/src/main.cpp)
target_link_libraries(floodwatch_solver PRIVATE floodwatch_core)

if(FW_HAS_CUDA)
    set_target_properties(floodwatch_core floodwatch_solver PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )
endif()

# CTest unit tests
if(FLOODWATCH_BUILD_TESTS)
    enable_testing()
    add_executable(test_swe_physics tests/test_swe_physics.cpp)
    target_link_libraries(test_swe_physics PRIVATE floodwatch_core)
    add_test(NAME swe_physics COMMAND test_swe_physics)

    add_executable(test_rainfall_risk tests/test_rainfall_risk.cpp)
    target_link_libraries(test_rainfall_risk PRIVATE floodwatch_core)
    add_test(NAME rainfall_risk COMMAND test_rainfall_risk)

    add_executable(test_parallel_equiv tests/test_parallel_equiv.cpp)
    target_link_libraries(test_parallel_equiv PRIVATE floodwatch_core)
    add_test(NAME parallel_equiv COMMAND test_parallel_equiv)
endif()
