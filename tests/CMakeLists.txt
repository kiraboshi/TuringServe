find_package(Threads REQUIRED)
add_executable(test-backend-ops test-backend-ops.cpp)
target_compile_features(test-backend-ops PRIVATE cxx_std_17)
target_link_libraries(test-backend-ops PRIVATE llama-common Threads::Threads)
add_test(NAME delta-net COMMAND test-backend-ops test -b CUDA0 -o GATED_DELTA_NET)

add_executable(test-neuron-lab test-neuron-lab.cpp)
target_compile_features(test-neuron-lab PRIVATE cxx_std_17)
target_include_directories(test-neuron-lab PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-neuron-lab PRIVATE llama llama-common Threads::Threads)
add_test(NAME test-neuron-lab COMMAND test-neuron-lab)

add_executable(test-server-lab
    test-server-lab.cpp
    ${PROJECT_SOURCE_DIR}/tools/server/server-lab.cpp
    ${PROJECT_SOURCE_DIR}/tools/server/server-common.cpp
    ${PROJECT_SOURCE_DIR}/tools/server/server-chat.cpp)
target_compile_features(test-server-lab PRIVATE cxx_std_17)
target_include_directories(test-server-lab PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/server
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-server-lab PRIVATE llama llama-common mtmd Threads::Threads)
add_test(NAME test-server-lab COMMAND test-server-lab)
