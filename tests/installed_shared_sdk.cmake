set(scratch "${CMAKE_CURRENT_BINARY_DIR}/installed-sdk-test")
set(prefix "${scratch}/SDK with spaces")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${CMAKE_CURRENT_BINARY_DIR}"
                        --config "${CONFIG}" --prefix "${prefix}"
                COMMAND_ERROR_IS_FATAL ANY)
file(WRITE "${scratch}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.22)
project(Bundle LANGUAGES NONE)
find_package(Fulgur CONFIG REQUIRED PATHS "${SDK_PREFIX}" NO_DEFAULT_PATH)
if(NOT TARGET Fulgur::fulgur)
    message(FATAL_ERROR "The installed shared SDK did not export Fulgur::fulgur")
endif()
]=])
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${scratch}"
                        -B "${scratch}/consumer" -G "${GENERATOR}" "-DSDK_PREFIX=${prefix}"
                COMMAND_ERROR_IS_FATAL ANY)
