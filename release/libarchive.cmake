cmake_minimum_required(VERSION 3.26)

cmake_path(CONVERT "${WORK_DIR}" TO_CMAKE_PATH_LIST WORK_DIR NORMALIZE)
if(NOT IS_ABSOLUTE "${WORK_DIR}")
    message(FATAL_ERROR "Pass an absolute -DWORK_DIR=path for the dependency build")
endif()

set(version 3.8.11)
set(archive "libarchive-${version}")
set(tarball "${WORK_DIR}/${archive}.tar.gz")
file(MAKE_DIRECTORY "${WORK_DIR}")
file(DOWNLOAD "https://github.com/libarchive/libarchive/releases/download/v${version}/${archive}.tar.gz"
    "${tarball}" TLS_VERIFY ON
    EXPECTED_HASH SHA256=900fe9fc7237c2b04f090f3c3648de8fe597525771f5035016537ce2d667d12b)
file(ARCHIVE_EXTRACT INPUT "${tarball}" DESTINATION "${WORK_DIR}")

set(options -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF)
foreach(feature IN ITEMS WERROR TEST TAR CPIO CAT UNZIP INSTALL OPENSSL LIBB2 LZ4 LZO LZMA
        ZSTD ZLIB BZip2 LIBXML2 BSDXML EXPAT PCREPOSIX PCRE2POSIX XATTR ACL ICONV MD)
    list(APPEND options "-DENABLE_${feature}=OFF")
endforeach()
if(CMAKE_HOST_WIN32)
    list(APPEND options -G "Visual Studio 17 2022" -A x64
        -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded)
    set(library "libarchive/Release/archive.lib")
else()
    list(APPEND options -G Ninja)
    set(library "libarchive/libarchive.a")
endif()

execute_process(COMMAND "${CMAKE_COMMAND}" -S "${WORK_DIR}/${archive}"
    -B "${WORK_DIR}/build" ${options} COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${WORK_DIR}/build"
    --config Release --target archive_static COMMAND_ERROR_IS_FATAL ANY)

file(WRITE "${WORK_DIR}/fulgur-libarchive.cmake"
    "set(FULGUR_LIBARCHIVE_SOURCE \"${WORK_DIR}/${archive}\" CACHE PATH \"Pinned libarchive source\")\n"
    "set(FULGUR_LIBARCHIVE_LIBRARY \"${WORK_DIR}/build/${library}\" CACHE FILEPATH \"Pinned libarchive library\")\n")
