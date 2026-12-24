if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64)$")
    message(FATAL_ERROR "OpenVINO: OpenVINO toolkit supports x86-64 and arm64 but not ${CMAKE_SYSTEM_PROCESSOR}")
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime Threading)
find_package(OpenCL REQUIRED)

message(STATUS "Found OpenVINO: ${OpenVINO_DIR} (found version \"${OpenVINO_VERSION}\")")

# The backend is the same for every frontend; frontend.h is the seam to the OpenVINO frontend that converts ggml graphs,
# and exactly one implementation is built: the in-tree translator in openvino/ (default), or the OpenVINO GGUF
# frontend in frontend-gguf/ with GGML_OPENVINO_GGUF_FRONTEND=ON.
option(GGML_OPENVINO_GGUF_FRONTEND "ggml: OPENVINO backend translates graphs with the OpenVINO GGUF frontend (needs openvino::frontend::gguf) instead of the in-tree legacy translator" OFF)
if (GGML_OPENVINO_GGUF_FRONTEND)
    if (NOT TARGET openvino::frontend::gguf)
        message(FATAL_ERROR "GGML_OPENVINO_GGUF_FRONTEND=ON requires the OpenVINO GGUF frontend target "
                            "openvino::frontend::gguf, which this OpenVINO (${OpenVINO_DIR}) does not provide. "
                            "Use an OpenVINO build that includes the GGUF frontend, or configure with "
                            "-DGGML_OPENVINO_GGUF_FRONTEND=OFF to use the in-tree translator.")
    endif()
    # frontend-gguf/ov-frontend.cpp includes GGUF frontend headers that are newer than the target itself
    # (https://github.com/openvinotoolkit/openvino/pull/38769): OpenVINO 2026.5 exports the target without them.
    # an installed OpenVINO puts the frontend headers next to the runtime's, a build tree on the frontend target only
    get_target_property(GGML_OPENVINO_RUNTIME_INCLUDE_DIRS openvino::runtime INTERFACE_INCLUDE_DIRECTORIES)
    get_target_property(GGML_OPENVINO_GGUF_INCLUDE_DIRS openvino::frontend::gguf INTERFACE_INCLUDE_DIRECTORIES)
    find_path(GGML_OPENVINO_GGUF_FRONTEND_INCLUDE_DIR openvino/frontend/gguf/push_scale_before_matmul.hpp
              PATHS ${GGML_OPENVINO_GGUF_INCLUDE_DIRS} ${GGML_OPENVINO_RUNTIME_INCLUDE_DIRS} NO_DEFAULT_PATH)
    if (NOT GGML_OPENVINO_GGUF_FRONTEND_INCLUDE_DIR)
        message(FATAL_ERROR "GGML_OPENVINO_GGUF_FRONTEND=ON requires openvino/frontend/gguf/push_scale_before_matmul.hpp, "
                            "which this OpenVINO (${OpenVINO_DIR}) does not provide. Use an OpenVINO build with "
                            "https://github.com/openvinotoolkit/openvino/pull/38769, or configure with "
                            "-DGGML_OPENVINO_GGUF_FRONTEND=OFF to use the in-tree translator.")
    endif()
    message(STATUS "OpenVINO backend: converting graphs with frontend-gguf/")
else()
    message(STATUS "OpenVINO backend: converting graphs with the in-tree translator in openvino/")
endif()

file(GLOB_RECURSE GGML_HEADERS_OPENVINO "*.h" "*.hpp")
file(GLOB_RECURSE GGML_SOURCES_OPENVINO "*.cpp")
if (GGML_OPENVINO_GGUF_FRONTEND)
    # the GGUF frontend replaces the in-tree translator (openvino/*.cpp and openvino/op/*.cpp); the shared passes in
    # openvino/pass/, openvino/pass_registry/ and openvino/rt_info/ are still built
    list(FILTER GGML_SOURCES_OPENVINO EXCLUDE REGEX "/openvino/[^/]+\\.cpp$")
    list(FILTER GGML_SOURCES_OPENVINO EXCLUDE REGEX "/openvino/op/[^/]+\\.cpp$")
else()
    list(FILTER GGML_HEADERS_OPENVINO EXCLUDE REGEX "/frontend-gguf/")
    list(FILTER GGML_SOURCES_OPENVINO EXCLUDE REGEX "/frontend-gguf/")
endif()

ggml_add_backend_library(ggml-openvino
    ${GGML_SOURCES_OPENVINO}
    ${GGML_HEADERS_OPENVINO}
)

target_link_libraries(ggml-openvino PRIVATE openvino::runtime openvino::threading OpenCL::OpenCL)
if (GGML_OPENVINO_GGUF_FRONTEND)
    target_link_libraries(ggml-openvino PRIVATE openvino::frontend::gguf)
    target_compile_definitions(ggml-openvino PRIVATE GGML_OPENVINO_GGUF_FRONTEND)
endif()

# the OpenVINO RTTI macros take one argument and leave __VA_ARGS__ empty, which -Wpedantic reports
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(ggml-openvino PRIVATE -Wno-gnu-zero-variadic-macro-arguments)
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(ggml-openvino PRIVATE -Wno-pedantic)
endif()

if (WIN32)
    target_link_libraries(ggml-openvino PRIVATE psapi)
endif()
