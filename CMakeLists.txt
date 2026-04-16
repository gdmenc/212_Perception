cmake_minimum_required(VERSION 3.16)
project(my_realsense_project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(realsense2 REQUIRED)
find_package(OpenCV REQUIRED)

include_directories( ${OpenCV_INCLUDE_DIRS} )

add_executable(my_realsense_app
    src/main.cpp
)

target_link_libraries(my_realsense_app
    ${realsense2_LIBRARY}
    ${OpenCV_LIBS}
)

add_executable(color_detection
    src/color_detection.cpp
)

target_link_libraries(color_detection
    ${realsense2_LIBRARY}
    ${OpenCV_LIBS}
)