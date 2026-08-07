cmake_minimum_required(VERSION 3.10)
project(GA_Project CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

# مسیرهای include
include_directories(src/engine)

# کامپایل کتابخانه اصلی LGP
add_library(uns_engine SHARED src/engine/uns_engine_production.cpp)
target_link_libraries(uns_engine PRIVATE OpenMP::OpenMP_CXX)
set_target_properties(uns_engine PROPERTIES 
    OUTPUT_NAME "uns_engine"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/build"
)

# تعریف فلگ‌های بهینه‌سازی کامپایلر
target_compile_options(uns_engine PRIVATE -O3 -fPIC)
