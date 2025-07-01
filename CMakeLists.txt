cmake_minimum_required(VERSION 3.0.0)
project(yolo_ort)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Paths to OpenCV and ONNX Runtime
set(OpenCV_DIR "C:/Users/Shrey/Downloads/opencv/build/x64/vc15/lib")
set(ONNXRUNTIME_DIR "C:/Users/Shrey/Desktop/c++_project/Depths-CPP/onnxruntime-win-x64-1.17.1")
message(STATUS "ONNXRUNTIME_DIR: ${ONNXRUNTIME_DIR}")

# Find OpenCV
find_package(OpenCV REQUIRED)

# Include directories
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_DIR}/include
    ${PROJECT_SOURCE_DIR}/YOLOs-CPP/include
    ${PROJECT_SOURCE_DIR}/Depths-CPP/include
)
# === Executables ===
add_executable(image_yolo_depth     src/image_yolo_depth.cpp)
add_executable(camera_yolo_depth    src/camera_yolo_depth.cpp)
add_executable(video_yolo_depth     src/video_yolo_depth.cpp)

# === Compile features ===
foreach(target image_yolo_depth camera_yolo_depth video_yolo_depth )
    target_compile_features(${target} PRIVATE cxx_std_14)
    target_include_directories(${target} PRIVATE "${ONNXRUNTIME_DIR}/include")
    target_link_libraries(${target} ${OpenCV_LIBS})
endforeach()

# === Platform-specific linking ===
if(UNIX)
    message(STATUS "We are building on Linux!")
    foreach(target image_yolo_depth camera_yolo_depth video_yolo_depth)
        target_link_libraries(${target} "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so")
    endforeach()
elseif(APPLE)
    message(STATUS "We are building on macOS!")
    foreach(target image_yolo_depth camera_yolo_depth video_yolo_depth)
        target_link_libraries(${target} "${ONNXRUNTIME_DIR}/lib/libonnxruntime.dylib")
    endforeach()
elseif(WIN32)
    message(STATUS "We are building on Windows!")
    foreach(target image_yolo_depth camera_yolo_depth video_yolo_depth)
        target_link_libraries(${target} "${ONNXRUNTIME_DIR}/lib/onnxruntime.lib")
    endforeach()
endif()
