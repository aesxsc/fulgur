set(scratch "${CMAKE_CURRENT_BINARY_DIR}/installed-sdk-test")
set(prefix "${scratch}/SDK with spaces")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${CMAKE_CURRENT_BINARY_DIR}"
                        --config "${CONFIG}" --prefix "${prefix}"
                COMMAND_ERROR_IS_FATAL ANY)
file(WRITE "${scratch}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.22)
project(Bundle LANGUAGES NONE)
find_package(Fulgur CONFIG REQUIRED PATHS "${SDK_PREFIX}" NO_DEFAULT_PATH)
if(BUILD_CONSUMER)
    enable_language(C)
    add_executable(roundtrip roundtrip.c)
    target_link_libraries(roundtrip PRIVATE Fulgur::fulgur)
    if(WIN32)
        add_custom_command(TARGET roundtrip POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                           "$<TARGET_FILE:Fulgur::fulgur>" "$<TARGET_FILE_DIR:roundtrip>")
    endif()
    enable_testing()
    add_test(NAME roundtrip COMMAND roundtrip)
endif()
]=])
file(WRITE "${scratch}/roundtrip.c" [=[
#include <fulgur.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const char input[] = "Installed Fulgur C SDK";
    char restored[sizeof input];
    size_t capacity = fg_compress_checked_bound(sizeof input);
    void *archive = malloc(capacity);
    size_t archive_size = 0, restored_size = 0;
    fg_encoder *encoder = NULL;
    if (!archive) return 1;
    fg_status status = fg_encoder_create_with_backend(&encoder, FG_FAST, FG_BACKEND_CPU, -1);
    if (status == FG_OK)
        status = fg_compress_checked(encoder, input, sizeof input, archive, capacity, &archive_size);
    fg_encoder_destroy(encoder);
    if (status == FG_OK)
        status = fg_decompress(archive, archive_size, restored, sizeof restored, &restored_size);
    free(archive);
    return status != FG_OK || restored_size != sizeof input || memcmp(input, restored, sizeof input);
}
]=])
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${scratch}"
                        -B "${scratch}/discovery" -G "${GENERATOR}" "-DSDK_PREFIX=${prefix}"
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${scratch}" -B "${scratch}/consumer" -G "${GENERATOR}"
                        "-DSDK_PREFIX=${prefix}" -DBUILD_CONSUMER=ON "-DCMAKE_C_COMPILER=${C_COMPILER}"
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${scratch}/consumer" --config "${CONFIG}"
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${scratch}/consumer"
                        -C "${CONFIG}" --output-on-failure
                COMMAND_ERROR_IS_FATAL ANY)
