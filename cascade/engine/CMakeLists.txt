set(TARGET llama-cascade-run)
add_executable(${TARGET} cascade-run.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)


set(TARGET llama-cascade-server)
add_executable(${TARGET} cascade-serve.cpp)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/tools/server ${CMAKE_SOURCE_DIR}/tools/mtmd ${CMAKE_SOURCE_DIR}/vendor)
target_link_libraries(${TARGET} PRIVATE server-context cpp-httplib llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

set(TARGET llama-cascade-stage)
add_executable(${TARGET} cascade-stage.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
