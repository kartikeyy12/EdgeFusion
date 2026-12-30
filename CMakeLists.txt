cmake_minimum_required(VERSION 3.22)
project(telemetry_pipeline VERSION 0.2.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD          20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS        OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)
add_compile_options("$<$<CONFIG:Release>:-O3>" "$<$<CONFIG:Debug>:-O0;-g3>")
# Tune for this machine, but not when building for another one.
if(NOT CMAKE_CROSSCOMPILING)
    add_compile_options("$<$<CONFIG:Release>:-march=native>")
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# ── The filter. Needs only Eigen, so it builds and tests anywhere. ───────────
add_library(fusion STATIC src/fusion/ekf.cpp src/telemetry/imu_simulator.cpp)
target_include_directories(fusion PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(fusion PUBLIC Eigen3::Eigen)

enable_testing()
add_executable(test_fusion tests/test_fusion.cpp)
target_link_libraries(test_fusion PRIVATE fusion)
add_test(NAME fusion COMMAND test_fusion)

add_executable(fusion_bench tools/fusion_bench.cpp)
target_link_libraries(fusion_bench PRIVATE fusion)

# ── The live pipeline ────────────────────────────────────────────────────────
option(BUILD_PIPELINE "Build the GStreamer / YOLO / ZeroMQ pipeline" ON)
if(BUILD_PIPELINE)
    find_package(PkgConfig REQUIRED)
    find_package(Threads REQUIRED)
    find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs dnn)
    pkg_check_modules(GST REQUIRED IMPORTED_TARGET
        gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0)
    pkg_check_modules(ZMQ REQUIRED IMPORTED_TARGET libzmq)

    add_executable(telemetry_pipeline
        src/main.cpp
        src/sim/scene.cpp
        src/vision/gst_pipeline.cpp)
    target_link_libraries(telemetry_pipeline PRIVATE
        fusion ${OpenCV_LIBS} PkgConfig::GST PkgConfig::ZMQ Threads::Threads)

    add_executable(calibrate_yolo tools/calibrate_yolo.cpp src/sim/scene.cpp)
    target_link_libraries(calibrate_yolo PRIVATE fusion ${OpenCV_LIBS})
endif()
