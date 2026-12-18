# Third-party code

- `nlohmann/json.hpp` — nlohmann/json 3.11.3, single header, MIT license
  (https://github.com/nlohmann/json). Full license text:
  `third_party/nlohmann/LICENSE.MIT`.
- `curl/include/curl/` — libcurl 8.20.0 public headers, curl license
  (https://curl.se/docs/copyright.html). Full license text:
  `third_party/curl/COPYING`. Only the headers are vendored; the build links
  the system `libcurl.so.4` (override with the `CURL_LIBRARY` CMake variable).
