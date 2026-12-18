add_library(pi_coding STATIC
  src/util.cpp
  src/messages.cpp
  src/session.cpp
  src/system_prompt.cpp
  src/tools.cpp
  src/models.cpp
  src/providers.cpp
  src/agent_session.cpp
  src/cli.cpp
)

target_include_directories(pi_coding PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pi_coding PUBLIC pi_agent Threads::Threads)
set_target_properties(pi_coding PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

add_executable(pi_cpp src/main.cpp)
target_link_libraries(pi_cpp PRIVATE pi_coding)
set_target_properties(pi_cpp PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

add_executable(coding_test
  test/coding_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../testing/test_main.cpp
)
target_include_directories(coding_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../testing)
target_link_libraries(coding_test PRIVATE pi_coding Threads::Threads)
set_target_properties(coding_test PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
add_test(NAME coding_test COMMAND coding_test)

add_executable(cli_test
  test/cli_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../testing/test_main.cpp
)
target_include_directories(cli_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../testing)
target_link_libraries(cli_test PRIVATE pi_coding Threads::Threads)
target_compile_definitions(cli_test PRIVATE PI_CPP_BIN="$<TARGET_FILE:pi_cpp>")
add_dependencies(cli_test pi_cpp)
set_target_properties(cli_test PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
add_test(NAME cli_test COMMAND cli_test)
