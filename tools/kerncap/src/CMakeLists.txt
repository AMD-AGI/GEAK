find_package(hsa-runtime64 REQUIRED HINTS ${ROCM_PATH})
find_package(hip REQUIRED HINTS ${ROCM_PATH})
find_package(rocprofiler-sdk REQUIRED HINTS ${ROCM_PATH})
find_package(amd_comgr REQUIRED HINTS ${ROCM_PATH})

# Vendored header-only dependencies
set(VENDOR_DIR "${CMAKE_SOURCE_DIR}/vendor")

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
    "${VENDOR_DIR}"
)

target_link_libraries(kerncap PRIVATE
    hsa-runtime64::hsa-runtime64
    rocprofiler-sdk::rocprofiler-sdk
    amd_comgr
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
    "${VENDOR_DIR}"
)

target_link_libraries(kerncap-replay PRIVATE
    hsa-runtime64::hsa-runtime64
    hip::host
    amd_comgr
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

# Source assets used by ``kerncap generate-pair-harness``.  The generated
# project compiles its own verify_hsaco binary and therefore does not depend on
# an installed kerncap-replay executable.
install(FILES
    replay.cpp
    kernarg_metadata.cpp
    kernarg_metadata.hpp
    symbol_lookup.hpp
    kerncap_log.hpp
    DESTINATION share/pair_harness
)
install(FILES
    "${VENDOR_DIR}/nlohmann/json.hpp"
    DESTINATION share/pair_harness
)
