set(FREETPU_SOURCE_DIR "" CACHE PATH "ggml-edgetpu: optional path to freesilicon/freetpu checkout")
set(OPENBUENOS_DIR "" CACHE PATH "ggml-edgetpu: optional path to libopenbuenos root or install prefix")

if (ANDROID)
    set(_ggml_edgetpu_mock_default OFF)
else()
    set(_ggml_edgetpu_mock_default ON)
endif()
option(GGML_EDGETPU_ALLOW_MOCK_SHIM "ggml-edgetpu: fall back to built-in host mock shim when libopenbuenos is not found" ${_ggml_edgetpu_mock_default})

if (NOT FREETPU_SOURCE_DIR AND DEFINED ENV{FREETPU_SOURCE_DIR} AND NOT "$ENV{FREETPU_SOURCE_DIR}" STREQUAL "")
    set(FREETPU_SOURCE_DIR "$ENV{FREETPU_SOURCE_DIR}")
endif()

if (NOT OPENBUENOS_DIR AND DEFINED ENV{OPENBUENOS_DIR} AND NOT "$ENV{OPENBUENOS_DIR}" STREQUAL "")
    set(OPENBUENOS_DIR "$ENV{OPENBUENOS_DIR}")
endif()

set(_ob_target "")
set(_ob_lib "")
set(_ob_inc "")
set(_ob_src_dir "")

if (FREETPU_SOURCE_DIR)
    if (EXISTS "${FREETPU_SOURCE_DIR}/libopenbuenos/CMakeLists.txt")
        set(_ob_src_dir "${FREETPU_SOURCE_DIR}/libopenbuenos")
    elseif (EXISTS "${FREETPU_SOURCE_DIR}/CMakeLists.txt" AND EXISTS "${FREETPU_SOURCE_DIR}/include/openbuenos.h")
        set(_ob_src_dir "${FREETPU_SOURCE_DIR}")
    else()
        message(FATAL_ERROR "ggml-edgetpu: FREETPU_SOURCE_DIR='${FREETPU_SOURCE_DIR}' does not contain libopenbuenos/CMakeLists.txt")
    endif()
endif()

if (_ob_src_dir)
    if (NOT TARGET openbuenos::openbuenos)
        set(OPENBUENOS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(OPENBUENOS_INSTALL_SELFTEST OFF CACHE BOOL "" FORCE)
        add_subdirectory("${_ob_src_dir}" "${CMAKE_CURRENT_BINARY_DIR}/openbuenos" EXCLUDE_FROM_ALL)
    endif()
    set(_ob_target openbuenos::openbuenos)
endif()

if (NOT _ob_target AND OPENBUENOS_DIR)
    if (ANDROID)
        set(_ob_candidates
            "${OPENBUENOS_DIR}/build/android-arm64/libopenbuenos.a"
            "${OPENBUENOS_DIR}/lib/android-arm64/libopenbuenos.a"
            "${OPENBUENOS_DIR}/build/libopenbuenos.a")
    else()
        set(_ob_candidates
            "${OPENBUENOS_DIR}/build/linux-arm64/libopenbuenos.a"
            "${OPENBUENOS_DIR}/build/host/libopenbuenos.a"
            "${OPENBUENOS_DIR}/lib/linux-arm64/libopenbuenos.a"
            "${OPENBUENOS_DIR}/lib/host/libopenbuenos.a"
            "${OPENBUENOS_DIR}/lib/aarch64-linux-gnu/libopenbuenos.a"
            "${OPENBUENOS_DIR}/lib/libopenbuenos.a"
            "${OPENBUENOS_DIR}/lib64/libopenbuenos.a"
            "${OPENBUENOS_DIR}/build/libopenbuenos.a")
    endif()
    foreach(_cand IN LISTS _ob_candidates)
        if (EXISTS "${_cand}")
            set(_ob_lib "${_cand}")
            break()
        endif()
    endforeach()
    if (EXISTS "${OPENBUENOS_DIR}/include/openbuenos.h")
        set(_ob_inc "${OPENBUENOS_DIR}/include")
    endif()
    if (NOT _ob_lib AND EXISTS "${OPENBUENOS_DIR}/CMakeLists.txt" AND EXISTS "${OPENBUENOS_DIR}/include/openbuenos.h")
        if (NOT TARGET openbuenos::openbuenos)
            set(OPENBUENOS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            set(OPENBUENOS_INSTALL_SELFTEST OFF CACHE BOOL "" FORCE)
            add_subdirectory("${OPENBUENOS_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/openbuenos" EXCLUDE_FROM_ALL)
        endif()
        set(_ob_target openbuenos::openbuenos)
    endif()
endif()

if (NOT _ob_target AND NOT _ob_lib)
    find_package(openbuenos CONFIG QUIET)
    if (TARGET openbuenos::openbuenos)
        set(_ob_target openbuenos::openbuenos)
    elseif (NOT ANDROID)
        find_library(_ob_sys_lib NAMES openbuenos
            PATHS /usr /usr/local
            PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu)
        find_path(_ob_sys_inc NAMES openbuenos.h
            PATHS /usr /usr/local
            PATH_SUFFIXES include)
        if (_ob_sys_lib AND _ob_sys_inc)
            set(_ob_lib "${_ob_sys_lib}")
            set(_ob_inc "${_ob_sys_inc}")
        endif()
    endif()
endif()

set(GGML_EDGETPU_SOURCES ggml-edgetpu.cpp)

if (_ob_target)
    message(STATUS "ggml-edgetpu: linking CMake target ${_ob_target}")
elseif (_ob_lib)
    message(STATUS "ggml-edgetpu: linking libopenbuenos library: ${_ob_lib}")
elseif (GGML_EDGETPU_ALLOW_MOCK_SHIM)
    message(STATUS "ggml-edgetpu: libopenbuenos not found; compiling built-in offline mock shim (set -DFREETPU_SOURCE_DIR=<path> or -DOPENBUENOS_DIR=<path> for hardware)")
    list(APPEND GGML_EDGETPU_SOURCES openbuenos_shim.c)
else()
    message(FATAL_ERROR "ggml-edgetpu: libopenbuenos not found (pass -DFREETPU_SOURCE_DIR=<path>, -DOPENBUENOS_DIR=<path>, install openbuenos, or set -DGGML_EDGETPU_ALLOW_MOCK_SHIM=ON)")
endif()

ggml_add_backend_library(ggml-edgetpu
    ${GGML_EDGETPU_SOURCES}
    ../../include/ggml-edgetpu.h
)

target_compile_features(ggml-edgetpu PRIVATE cxx_std_17)

if (_ob_target)
    target_link_libraries(ggml-edgetpu PRIVATE ${_ob_target})
    target_compile_definitions(ggml-edgetpu PRIVATE GGML_EDGETPU_LINKED_LIBOPENBUENOS=1)
elseif (_ob_lib)
    if (NOT _ob_inc)
        message(FATAL_ERROR "ggml-edgetpu: openbuenos.h not found alongside ${_ob_lib} (set -DOPENBUENOS_DIR=<path>)")
    endif()
    target_include_directories(ggml-edgetpu PRIVATE "${_ob_inc}")
    target_link_libraries(ggml-edgetpu PRIVATE "${_ob_lib}")
    target_compile_definitions(ggml-edgetpu PRIVATE GGML_EDGETPU_LINKED_LIBOPENBUENOS=1)
else()
    if (_ob_inc)
        target_include_directories(ggml-edgetpu PRIVATE "${_ob_inc}")
    else()
        target_include_directories(ggml-edgetpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/shim")
    endif()
    target_compile_definitions(ggml-edgetpu PRIVATE GGML_EDGETPU_LINKED_LIBOPENBUENOS=0)
endif()

if (NOT WIN32)
    target_link_libraries(ggml-edgetpu PRIVATE m)
    if (NOT ANDROID)
        find_package(Threads REQUIRED)
        target_link_libraries(ggml-edgetpu PRIVATE Threads::Threads)
    endif()
endif()
