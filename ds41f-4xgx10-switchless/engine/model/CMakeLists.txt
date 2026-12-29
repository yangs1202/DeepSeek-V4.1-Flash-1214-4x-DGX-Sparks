add_library(dsmodel STATIC model.cu ops.cu fused.cu sample.cu prefill.cu state.cu spec.cu wave_probe.cu spill.cpp attic.cpp vmm.cpp live_kv.cpp)
target_include_directories(dsmodel PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(dsmodel PUBLIC dsattn dsk_kernels dsgb10_comm engram dsw_loader dspark)

add_executable(coll_tests tests/coll_tests.cu)
target_include_directories(coll_tests PRIVATE ${CMAKE_SOURCE_DIR}/attn/tests)
target_link_libraries(coll_tests dsmodel)

# B3: the batch spec step's layout and verdicts (spec_batch.h) against a host reference; host only, no GPU
# Compile the host reference and copy matcher without CUDA runtime registration.
set_source_files_properties(tests/spec_batch_test.cu PROPERTIES LANGUAGE CXX)
add_executable(spec_batch_test tests/spec_batch_test.cu)
target_include_directories(spec_batch_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

set_source_files_properties(tests/sample_exact_test.cu PROPERTIES LANGUAGE CXX)
add_executable(sample_exact_test tests/sample_exact_test.cu)
target_include_directories(sample_exact_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# Profiling builds (-DDSGB10_NVTX=ON): NVTX ranges per turn, chunk, layer and part for nsys (model/nvtx.h),
# and DSGB10_ROUTE_DUMP (model/prefill.cu). The ranges cost nothing without a profiler attached.
option(DSGB10_NVTX "NVTX ranges in the model and the server, for nsys" OFF)
if(DSGB10_NVTX)
  target_compile_definitions(dsmodel PUBLIC DSGB10_NVTX)
endif()
add_executable(scratch_arena_test tests/scratch_arena_test.cpp)
# The live KV's memory (live_kv.h): its bookkeeping against a stand-in driver (no GPU), and what it asks of the real one
add_executable(live_kv_test tests/live_kv_test.cpp live_kv.cpp)
target_include_directories(live_kv_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
add_executable(kv_alias_test tests/kv_alias_test.cu)
target_link_libraries(kv_alias_test dsmodel)
