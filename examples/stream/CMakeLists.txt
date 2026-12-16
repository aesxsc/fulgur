cmake_minimum_required(VERSION 3.22)
project(FulgurStreamExample LANGUAGES C)

find_package(Fulgur CONFIG REQUIRED)
add_executable(stream stream.c)
target_compile_features(stream PRIVATE c_std_11)
target_link_libraries(stream PRIVATE Fulgur::fulgur)
