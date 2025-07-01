cmake_minimum_required(VERSION 3.10)
project(yolo_depth_integration)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -------------------------------
# Find OpenCV from downloaded build
# -------------------------------
if(NOT DEFINED OpenCV_DIR)
    set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/build/deps/opencv/build/x64/vc15/lib")  # ✅ Fixed for Windows layout
endif()
set(CMAKE_PREFIX_PATH "${OpenCV_DIR}")  # ✅ Add this line to guide CMake
find_package(OpenCV REQUIRED)


# -------------------------------
# Include ONNX Runtime
# -------------------------------
if(NOT DEFINED ONNXRUNTIME_DIR)
    set(ONNXRUNTIME_DIR "${CMAKE_SOURCE_DIR}/build/deps/onnxruntime")
endif()

# -------------------------------
# Include directories
# -------------------------------
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_DIR}/include
    ${PROJECT_SOURCE_DIR}/YOLOs-CPP/include
    ${PROJECT_SOURCE_DIR}/Depths-CPP/include
)

# -------------------------------
# Executables
# -------------------------------
add_executable(image_yolo_depth   src/image_yolo_depth.cpp)
add_executable(video_yolo_depth   src/video_yolo_depth.cpp)
add_executable(camera_yolo_depth  src/camera_yolo_depth.cpp)

# -------------------------------
# Compile & Link
# -------------------------------
foreach(target image_yolo_depth video_yolo_depth camera_yolo_depth)
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_include_directories(${target} PRIVATE ${ONNXRUNTIME_DIR}/include)
    target_link_libraries(${target} ${OpenCV_LIBS})

    if(WIN32)
        target_link_libraries(${target} "${ONNXRUNTIME_DIR}/lib/onnxruntime.lib")
    elseif(APPLE)
        target_link_libraries(${target} "${ONNXRUNTIME_DIR}/lib/libonnxruntime.dylib")
    else()
        target_link_libraries(${target} "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so")
    endif()
endforeach()

message(STATUS "✅ OpenCV version: ${OpenCV_VERSION}")
message(STATUS "✅ ONNX Runtime DIR: ${ONNXRUNTIME_DIR}")
