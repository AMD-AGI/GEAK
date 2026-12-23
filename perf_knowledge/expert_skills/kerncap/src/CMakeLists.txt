find_package(hsa-runtime64 REQUIRED HINTS ${ROCM_PATH})
find_package(hip REQUIRED HINTS ${ROCM_PATH})
find_package(rocprofiler-sdk REQUIRED HINTS ${ROCM_PATH})
find_package(amd_comgr REQUIRED HINTS ${ROCM_PATH})
find_package(nlohmann_json 3.2.0 REQUIRED)

add_library(kerncap SHARED
    kerncap.hip
    kernarg_metadata.cpp
)

set_target_properties(kerncap PROPERTIES
    OUTPUT_NAME "kerncap"
    PREFIX "lib"
    CXX_STANDARD 20
    HIP_STANDARD 20
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
)

target_include_directories(kerncap PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(kerncap PRIVATE
    hsa-runtime64::hsa-runtime64
    rocprofiler-sdk::rocprofiler-sdk
    amd_comgr
    nlohmann_json::nlohmann_json
)

target_compile_definitions(kerncap PRIVATE AMD_INTERNAL_BUILD)

target_compile_options(kerncap PRIVATE
    -Wall -Wextra
    $<$<CONFIG:Debug>:-O0 -ggdb>
    $<$<CONFIG:Release>:-O2>
)

install(TARGETS kerncap
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)

# kerncap-replay: VA-faithful HSA kernel replay binary
#
# kernarg_metadata.cpp is linked in so replay can parse a --hsaco variant's
# own AMDGPU-note .kernarg_segment_size: assembly-origin kernels (aiter hand-
# written asm, Tensile rocBLAS) don't expose the HSA kernarg symbol attribute,
# so a variant is accepted only when its note independently agrees with the
# captured size.
add_executable(kerncap-replay replay.cpp kernarg_metadata.cpp)

set_target_properties(kerncap-replay PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

target_include_directories(kerncap-replay PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(kerncap-replay PRIVATE
    hsa-runtime64::hsa-runtime64
    hip::host
    amd_comgr
    nlohmann_json::nlohmann_json
)

target_compile_definitions(kerncap-replay PRIVATE AMD_INTERNAL_BUILD)

# Allow unresolved symbols from hsa-runtime64's transitive dependencies
# (drm, elf, numa) which are resolved at runtime but may not be in the
# build-time linker's search path (e.g., conda's compiler_compat ld).
target_link_options(kerncap-replay PRIVATE "LINKER:--allow-shlib-undefined")

target_compile_options(kerncap-replay PRIVATE
    -Wall -Wextra
    $<$<CONFIG:Debug>:-O0 -ggdb>
    $<$<CONFIG:Release>:-O2>
)

install(TARGETS kerncap-replay RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")

# Load-only clean-cold flush kernel, located by replay at
# <replay binary dir>/kerncap_flush_read.co (or KERNCAP_RESTORE_READ_FLUSH_CO).
if(NOT KERNCAP_FLUSH_READ_ARCH)
    if(CMAKE_HIP_ARCHITECTURES)
        list(GET CMAKE_HIP_ARCHITECTURES 0 _kerncap_flush_arch)
    else()
        set(_kerncap_flush_arch gfx942)
    endif()
    set(KERNCAP_FLUSH_READ_ARCH "${_kerncap_flush_arch}" CACHE STRING
        "GPU architecture of kerncap_flush_read.co")
endif()
if(NOT ROCM_PATH)
    set(ROCM_PATH "/opt/rocm")
endif()
set(KERNCAP_FLUSH_READ_CO "${CMAKE_CURRENT_BINARY_DIR}/kerncap_flush_read.co")
add_custom_command(
    OUTPUT "${KERNCAP_FLUSH_READ_CO}"
    COMMAND "${ROCM_PATH}/llvm/bin/clang" -x assembler -target amdgcn-amd-amdhsa
        -mcpu=${KERNCAP_FLUSH_READ_ARCH} -c "${CMAKE_CURRENT_SOURCE_DIR}/flush_read.s"
        -o "${CMAKE_CURRENT_BINARY_DIR}/flush_read.o"
    COMMAND "${ROCM_PATH}/llvm/bin/ld.lld" -shared
        "${CMAKE_CURRENT_BINARY_DIR}/flush_read.o" -o "${KERNCAP_FLUSH_READ_CO}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/flush_read.s"
)
add_custom_target(kerncap-flush-read ALL DEPENDS "${KERNCAP_FLUSH_READ_CO}")
install(FILES "${KERNCAP_FLUSH_READ_CO}" DESTINATION "${CMAKE_INSTALL_BINDIR}")

# Source assets used by ``kerncap generate-pair-harness``.  The generated
# project compiles its own verify_hsaco binary and therefore does not depend on
# an installed kerncap-replay executable. JSON comes from system
# nlohmann-json3-dev (see ensure_kerncap.sh), not a vendored copy.
install(FILES
    replay.cpp
    kernarg_metadata.cpp
    kernarg_metadata.hpp
    symbol_lookup.hpp
    kerncap_log.hpp
    kerncap_read_flush.hpp
    flush_read.s
    DESTINATION share/pair_harness
)
