find_package(Threads REQUIRED)
set(http ${PROJECT_SOURCE_DIR}/tools/server)
add_library(server-core STATIC
    ${http}/server-chat.cpp
    ${http}/server-common.cpp
    ${http}/server-context.cpp
    ${http}/server-http.cpp
    ${http}/server-lab.cpp
    ${http}/server-queue.cpp
    ${http}/server-task.cpp
    ${http}/server-tools.cpp
    ${http}/q4-rs-probe.cpp)
target_include_directories(server-core PUBLIC ${http} ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_compile_features(server-core PUBLIC cxx_std_17)
target_compile_definitions(server-core PRIVATE LLAMA_HTTP_NO_UI)
target_link_libraries(server-core PUBLIC llama llama-common mtmd cpp-httplib Threads::Threads ${CMAKE_DL_LIBS})

add_executable(turing-serve main.cpp)
target_compile_features(turing-serve PRIVATE cxx_std_17)
target_compile_definitions(turing-serve PRIVATE LLAMA_HTTP_NO_UI)
target_link_libraries(turing-serve PRIVATE server-core)

# Compile a separate copy of the handlers. No listener, worker or production route.
if (NOT GGML_CUDA)
    get_target_property(renderer_sources server-core SOURCES)
    add_executable(renderer-parity EXCLUDE_FROM_ALL renderer-parity.cpp ${renderer_sources})
    target_include_directories(renderer-parity PRIVATE ${http} ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
    target_compile_features(renderer-parity PRIVATE cxx_std_17)
    target_compile_definitions(renderer-parity PRIVATE LLAMA_HTTP_NO_UI TURING_RENDERER_TEST)
    target_link_libraries(renderer-parity PRIVATE llama llama-common mtmd cpp-httplib Threads::Threads ${CMAKE_DL_LIBS})
endif()

# Registration-only test. Use the same server core and initialization as turing-serve.
if (GGML_CUDA)
    add_executable(turing-route-test EXCLUDE_FROM_ALL main.cpp)
    target_compile_features(turing-route-test PRIVATE cxx_std_17)
    target_compile_definitions(turing-route-test PRIVATE LLAMA_HTTP_NO_UI TURING_TEST_TEMPLATE_ROUTE)
    target_link_libraries(turing-route-test PRIVATE server-core)
endif()
