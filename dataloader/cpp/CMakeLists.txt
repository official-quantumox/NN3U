cmake_minimum_required(VERSION 3.16)
project(nn3u_dataloader LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NN3U_BUILD_BENCHMARK "Build the standalone C++ dataloader benchmark executable" ON)

add_library(nn3u_dataloader SHARED
    dataloader_c_api.cpp
)

target_include_directories(nn3u_dataloader PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/lib
)

if(MSVC)
    target_compile_options(nn3u_dataloader PRIVATE /O2 /W4)
else()
    target_compile_options(nn3u_dataloader PRIVATE -O3 -Wall -Wextra -fPIC -fvisibility=hidden)
    if(MINGW)
        target_link_options(nn3u_dataloader PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
    target_link_libraries(nn3u_dataloader PRIVATE pthread)
endif()

set_target_properties(nn3u_dataloader PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..
)

if(NN3U_BUILD_BENCHMARK)
    add_executable(dataloader_benchmark
        dataloader_benchmark.cpp
        dataloader_c_api.cpp
    )

    target_include_directories(dataloader_benchmark PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/lib
    )

    if(MSVC)
        target_compile_options(dataloader_benchmark PRIVATE /O2 /W4)
    else()
        target_compile_options(dataloader_benchmark PRIVATE -O3 -Wall -Wextra)
        if(MINGW)
            target_link_options(dataloader_benchmark PRIVATE -static -static-libgcc -static-libstdc++)
        endif()
        target_link_libraries(dataloader_benchmark PRIVATE pthread)
    endif()
endif()
