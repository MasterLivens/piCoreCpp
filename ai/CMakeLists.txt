add_library(pi_ai STATIC
  src/types.cpp
  src/event_stream.cpp
  src/transcript.cpp
  src/validation.cpp
  src/streaming_json.cpp
  src/http.cpp
)

target_include_directories(pi_ai PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pi_ai PUBLIC Threads::Threads ${CURL_LIBRARY})
set_target_properties(pi_ai PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
