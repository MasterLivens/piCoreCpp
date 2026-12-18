cmake_minimum_required(VERSION 3.10)
project(pi_cpp CXX)

enable_testing()

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

add_definitions(-DPIC_CPP11)

include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/curl/include
)

find_package(Threads REQUIRED)
find_library(CURL_LIBRARY NAMES curl libcurl.so.4 libcurl-gnutls.so.4)
if(NOT CURL_LIBRARY)
  message(FATAL_ERROR "libcurl not found")
endif()


add_subdirectory(ai)
add_subdirectory(agent)
add_subdirectory(coding-agent)

