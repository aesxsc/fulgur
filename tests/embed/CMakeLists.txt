cmake_minimum_required(VERSION 3.26)
project(FulgurConsumer LANGUAGES C)

# Exercise a parent that owns its CLI name and enables its own tests.
set(BUILD_TESTING ON)
set(CMAKE_DISABLE_FIND_PACKAGE_LibArchive TRUE)
add_custom_target(fulgur)
set(source "${CMAKE_CURRENT_LIST_DIR}/../..")
add_subdirectory("${source}" vendor)
if(TARGET fg_test OR TARGET fg_c_api_test OR TARGET fulgur_installer_path
   OR EXISTS "${CMAKE_CURRENT_BINARY_DIR}/CPackConfig.cmake")
    message(FATAL_ERROR "Embedded Fulgur added standalone targets or packaging")
endif()

add_executable(consumer "${source}/tests/c_api.c")
target_compile_features(consumer PRIVATE c_std_11)
target_link_libraries(consumer PRIVATE Fulgur::fulgur)
