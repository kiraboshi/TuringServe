find_package(Threads REQUIRED)
add_executable(test-backend-ops test-backend-ops.cpp)
target_compile_features(test-backend-ops PRIVATE cxx_std_17)
target_link_libraries(test-backend-ops PRIVATE llama-common Threads::Threads)
add_test(NAME delta-net-cpu COMMAND test-backend-ops test -b CPU -o GATED_DELTA_NET)
add_test(NAME expert-swiglu-cpu COMMAND test-backend-ops test -b CPU -o EXPERT_SWIGLU)
set_tests_properties(expert-swiglu-cpu PROPERTIES ENVIRONMENT "TURINGSERVE_FUSE_EXPERTS=1"
    FAIL_REGULAR_EXPRESSION "0/0 tests passed")
add_test(NAME moe-decode-cpu COMMAND test-backend-ops test -b CPU -o MUL_MAT_ID
    -p "n_mats=16,n_used=8,.*n=1,k=(2048|512)$")
set_tests_properties(moe-decode-cpu PROPERTIES FAIL_REGULAR_EXPRESSION "0/0 tests passed")
if (GGML_CUDA)
    add_test(NAME delta-net COMMAND test-backend-ops test -b CUDA0 -o GATED_DELTA_NET)
    set_tests_properties(delta-net PROPERTIES LABELS "cuda")
endif()

find_program(TURINGSERVE_PYTHON_EXECUTABLE NAMES python python3)
if (NOT TURINGSERVE_PYTHON_EXECUTABLE)
    find_package(Python3 COMPONENTS Interpreter)
    set(TURINGSERVE_PYTHON_EXECUTABLE ${Python3_EXECUTABLE})
endif()
if (TURINGSERVE_PYTHON_EXECUTABLE)
    add_test(NAME python-neuron-lab
        COMMAND ${TURINGSERVE_PYTHON_EXECUTABLE} -m unittest discover -s ${PROJECT_SOURCE_DIR}/tools/neuron_lab -v)
    set_tests_properties(python-neuron-lab PROPERTIES LABELS "python")
endif()

add_executable(test-neuron-lab test-neuron-lab.cpp)
target_compile_features(test-neuron-lab PRIVATE cxx_std_17)
target_include_directories(test-neuron-lab PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-neuron-lab PRIVATE llama llama-common Threads::Threads)
add_test(NAME test-neuron-lab COMMAND test-neuron-lab)

if (LLAMA_BUILD_SERVER)
    add_executable(test-server-lab test-server-lab.cpp)
    target_compile_features(test-server-lab PRIVATE cxx_std_17)
    target_link_libraries(test-server-lab PRIVATE server-core)
    add_test(NAME test-server-lab COMMAND test-server-lab)
endif()

add_executable(test-q4-routing test-q4-routing.cpp)
target_compile_features(test-q4-routing PRIVATE cxx_std_17)
target_link_libraries(test-q4-routing PRIVATE ggml)
add_test(NAME q4-routing COMMAND test-q4-routing)

# Manual real-model test. Requires a local GGUF and exclusive GPU access.
add_executable(test-q4-rollback EXCLUDE_FROM_ALL test-q4-rollback.cpp)
target_compile_features(test-q4-rollback PRIVATE cxx_std_17)
target_link_libraries(test-q4-rollback PRIVATE llama ggml ggml-cpu)
