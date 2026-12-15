cmake_minimum_required(VERSION 3.26)
project(FulgurDeviceRoundtrip LANGUAGES C)

find_package(Fulgur CONFIG REQUIRED COMPONENTS CUDADevice)
find_package(CUDAToolkit REQUIRED)
add_executable(device_roundtrip roundtrip.c)
target_compile_features(device_roundtrip PRIVATE c_std_11)
target_link_libraries(device_roundtrip PRIVATE Fulgur::fulgur CUDA::cudart_static)
