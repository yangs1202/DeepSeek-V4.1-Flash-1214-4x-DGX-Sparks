# The engine: C++20 + CUDA for GB10 (sm_121a) only.
# Each line of work owns one subdirectory with its own CMakeLists.txt; it is picked up when present.
cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED CMAKE_CUDA_COMPILER)
  # CUDA 13.5 is opt-in (INSTALL_CUDA_135=1 passes it as CMAKE_CUDA_COMPILER): an installed one is not taken up
  # by itself while 13.0 is there.
  if(EXISTS /usr/local/cuda-13.0/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda-13.0/bin/nvcc)
  elseif(EXISTS /usr/local/cuda/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
  elseif(EXISTS /usr/local/cuda-13.5/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda-13.5/bin/nvcc)
  else()
    set(CMAKE_CUDA_COMPILER /usr/local/cuda-13.0/bin/nvcc)
  endif()
endif()
if(NOT DEFINED CUDAToolkit_ROOT)
  get_filename_component(_cuda_bin_dir "${CMAKE_CUDA_COMPILER}" DIRECTORY)
  get_filename_component(CUDAToolkit_ROOT "${_cuda_bin_dir}" DIRECTORY)
endif()
# Block-scaled MMA needs the arch-specific target: compute_121a/sm_121a (see docs/findings.md#tensor-cores).
set(CMAKE_CUDA_ARCHITECTURES OFF)
project(dsgb10 LANGUAGES CXX CUDA)

set(DSGB10_RANKS "4" CACHE STRING "Tensor parallel rank count (4 or 8)")
set_property(CACHE DSGB10_RANKS PROPERTY STRINGS 4 8)
if(NOT "${DSGB10_RANKS}" MATCHES "^(4|8)$")
  message(FATAL_ERROR "DSGB10_RANKS must be 4 or 8 (got '${DSGB10_RANKS}')")
endif()
add_compile_definitions(DSGB10_RANKS=${DSGB10_RANKS})

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -lineinfo")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

foreach(dir common weights comm kernels attn dspark engram model server tests)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${dir}/CMakeLists.txt)
    add_subdirectory(${dir})
  endif()
endforeach()

# This project's fleet file beside the binaries that read one (dsgb10_rank, ring_test, coll_tests), as
# fleet.conf, where they look by default; run4.sh and service.sh install their FLEET beside the copies
# they run, and --fleet FILE reads another.
foreach(dir server comm model)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/../fleet/homelab.conf ${CMAKE_BINARY_DIR}/${dir}/fleet.conf COPYONLY)
endforeach()
