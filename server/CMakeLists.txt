find_package(Threads REQUIRED)
set(http ${PROJECT_SOURCE_DIR}/tools/server)
add_executable(turing-serve
    main.cpp
    ${http}/server-chat.cpp
    ${http}/server-common.cpp
    ${http}/server-context.cpp
    ${http}/server-http.cpp
    ${http}/server-lab.cpp
    ${http}/server-queue.cpp
    ${http}/server-task.cpp
    ${http}/server-tools.cpp
    ${http}/q4-rs-probe.cpp)
target_include_directories(turing-serve PRIVATE ${http} ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_compile_features(turing-serve PRIVATE cxx_std_17)
target_compile_definitions(turing-serve PRIVATE LLAMA_HTTP_NO_UI)
target_link_libraries(turing-serve PRIVATE llama-common mtmd cpp-httplib Threads::Threads)
