add_executable(dsgb10_rank main.cpp cmd.cpp serve.cpp)
target_link_libraries(dsgb10_rank PRIVATE dsmodel)
# low-power waits (main.cpp): the CUDA driver library's sched_yield() calls bind to the executable's
target_link_options(dsgb10_rank PRIVATE "LINKER:--export-dynamic-symbol=sched_yield")
add_executable(weave_model tests/weave_model.cpp)  # the interleave's decisions (weave.h), model checked
add_executable(copy_index_test tests/copy_index_test.cpp)
add_executable(fork_anchor_test tests/fork_anchor_test.cpp)
add_executable(memwatch_test tests/memwatch_test.cpp)  # the memory watch's decisions (memwatch.h)
