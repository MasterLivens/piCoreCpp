add_library(pi_agent STATIC
  src/types.cpp
  src/stream_fn.cpp
  src/agent_loop.cpp
  src/agent.cpp
  src/proxy.cpp
)

target_include_directories(pi_agent PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pi_agent PUBLIC pi_ai Threads::Threads)
set_target_properties(pi_agent PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

add_executable(agent_loop_test
  test/agent_loop_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../testing/test_main.cpp
)
target_include_directories(agent_loop_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../testing)
target_link_libraries(agent_loop_test PRIVATE pi_agent Threads::Threads)
set_target_properties(agent_loop_test PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
add_test(NAME agent_loop_test COMMAND agent_loop_test)

add_executable(agent_test
  test/agent_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../testing/test_main.cpp
)
target_include_directories(agent_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../testing)
target_link_libraries(agent_test PRIVATE pi_agent Threads::Threads)
set_target_properties(agent_test PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
add_test(NAME agent_test COMMAND agent_test)

add_executable(ai_test
  ${CMAKE_CURRENT_SOURCE_DIR}/../ai/test/ai_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../testing/test_main.cpp
)
target_include_directories(ai_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../testing)
target_link_libraries(ai_test PRIVATE pi_agent Threads::Threads)
set_target_properties(ai_test PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
add_test(NAME ai_test COMMAND ai_test)
