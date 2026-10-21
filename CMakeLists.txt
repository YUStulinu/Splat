cmake_minimum_required(VERSION 3.24)
project(Splat VERSION 0.1.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(SPLAT_CUDA "Build the CUDA rasterizer and trainer (needs the CUDA toolkit)" ON)
option(SPLAT_TESTS "Build the tests" ON)
option(SPLAT_WERROR "Treat compiler warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(SPLAT_WITH_CUDA OFF)
if(SPLAT_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      # The GPU in this machine; pass -DCMAKE_CUDA_ARCHITECTURES=75;86;89 to build for others.
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(SPLAT_WITH_CUDA ON)
    message(STATUS "Splat: CUDA enabled (CUDA ${CUDAToolkit_VERSION}, architectures ${CMAKE_CUDA_ARCHITECTURES})")
  else()
    message(STATUS "Splat: no CUDA compiler found; building the CPU parts only")
  endif()
endif()

# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------
if(MSVC)
  set(SPLAT_CXX_WARNINGS /W4 /permissive- /utf-8 /Zc:__cplusplus /wd4324)
  if(SPLAT_WERROR)
    list(APPEND SPLAT_CXX_WARNINGS /WX)
  endif()
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN NOMINMAX)
  set(SPLAT_CXX_OPT /O2)
else()
  set(SPLAT_CXX_WARNINGS -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
  if(SPLAT_WERROR)
    list(APPEND SPLAT_CXX_WARNINGS -Werror)
  endif()
  set(SPLAT_CXX_OPT -O3)
endif()

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
include(FetchContent)
set(FETCHCONTENT_QUIET ON)
FetchContent_Declare(stb
  GIT_REPOSITORY https://github.com/nothings/stb.git
  GIT_TAG f58f558c120e9b32c217290b80bad1a0729fbb2c)
FetchContent_MakeAvailable(stb)

# ---------------------------------------------------------------------------
# Libraries
# ---------------------------------------------------------------------------
# CPU: datasets (COLMAP, images), PLY and web formats, the reference rasterizer.
file(GLOB SPLAT_CORE_SOURCES CONFIGURE_DEPENDS src/core/*.cpp src/data/*.cpp src/io/*.cpp)
add_library(splat_core STATIC ${SPLAT_CORE_SOURCES})
target_include_directories(splat_core PUBLIC src)
target_include_directories(splat_core SYSTEM PRIVATE ${stb_SOURCE_DIR})
target_compile_options(splat_core PRIVATE ${SPLAT_CXX_WARNINGS} $<$<CONFIG:Release,RelWithDebInfo>:${SPLAT_CXX_OPT}>)
find_package(Threads REQUIRED)
target_link_libraries(splat_core PUBLIC Threads::Threads)
# Also linked into the shared C API library.
set_target_properties(splat_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(SPLAT_CUDA_FLAGS -lineinfo --use_fast_math)
if(MSVC)
  # C4211 comes from the stub files nvcc generates for kernels in anonymous namespaces.
  list(APPEND SPLAT_CUDA_FLAGS -Xcompiler=/utf-8 -Xcompiler=/Zc:__cplusplus -Xcompiler=/Zc:preprocessor -Xcompiler=/wd4324 -Xcompiler=/wd4211)
endif()

if(SPLAT_WITH_CUDA)
  # GPU: the differentiable rasterizer, the losses, the optimizer and the trainer.
  file(GLOB SPLAT_GPU_SOURCES CONFIGURE_DEPENDS src/raster/*.cu src/train/*.cu src/train/*.cpp)
  add_library(splat_gpu STATIC ${SPLAT_GPU_SOURCES})
  target_link_libraries(splat_gpu PUBLIC splat_core CUDA::cudart_static)
  target_compile_definitions(splat_gpu PUBLIC SPLAT_WITH_CUDA)
  set_target_properties(splat_gpu PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)
  target_compile_options(splat_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SPLAT_CUDA_FLAGS}>
                                           $<$<COMPILE_LANGUAGE:CXX>:${SPLAT_CXX_WARNINGS}>)

  add_executable(splat src/app/main.cpp)
  target_link_libraries(splat PRIVATE splat_gpu)
  target_compile_options(splat PRIVATE ${SPLAT_CXX_WARNINGS})

  # A C API over the rasterizer, for Python (the Anvil integration).
  add_library(splat_capi SHARED src/capi/splat_capi.cu)
  target_link_libraries(splat_capi PRIVATE splat_gpu)
  target_compile_options(splat_capi PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SPLAT_CUDA_FLAGS}>)
  set(SPLAT_TEST_LIB splat_gpu)
else()
  set(SPLAT_TEST_LIB splat_core)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(SPLAT_TESTS)
  enable_testing()
  file(GLOB SPLAT_TEST_SOURCES CONFIGURE_DEPENDS tests/*.cpp)
  add_executable(splat_tests ${SPLAT_TEST_SOURCES})
  target_link_libraries(splat_tests PRIVATE ${SPLAT_TEST_LIB})
  target_include_directories(splat_tests PRIVATE tests)
  target_compile_options(splat_tests PRIVATE ${SPLAT_CXX_WARNINGS} $<$<CONFIG:Release,RelWithDebInfo>:${SPLAT_CXX_OPT}>)
  target_compile_definitions(splat_tests PRIVATE SPLAT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME unit COMMAND splat_tests)
endif()
