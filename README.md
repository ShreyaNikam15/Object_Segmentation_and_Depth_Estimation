### ✅ `README.md`

# 🧠 YOLO + DepthAnything Integration in C++

A C++ project that integrates object detection (YOLO) and monocular depth estimation (DepthAnything) to perform inference on images, videos, or live camera streams.

---

## 📦 Features

- ✅ Object segmentation using YOLO (ONNX Runtime)
- ✅ Depth estimation using DepthAnything (ONNX Runtime)
- ✅ Real-time OpenCV-based visualization
- ✅ Modular execution:
  - 🖼️ Static Images: `image_yolo_depth`
  - 🎞️ Video Files: `video_yolo_depth`
  - 📷 Live Camera: `camera_yolo_depth`
- ✅ Cross-platform (Windows, Linux)

---

## 🏗️ Build Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/wiserli/cv-cpp.git
cd cv-cpp
```

---

### ⚙️ Requirements

- C++17 or later
- CMake ≥ 3.14
- OpenCV ≥ 4.5.5 _(automatically downloaded by `build.sh`in build/deps)_
- ONNX Runtime _(automatically downloaded by `build.sh` in build/deps)_
- CUDA Toolkit ≥ 11.0 _(optional, for GPU support)_

---

### 2. Build the Project

Run the build script:

```bash
./build.sh
```

🔁 It will:

- Download and extract OpenCV and ONNX Runtime
- Configure and compile the project using CMake and MSVC/GCC

---

### 3. Copy OpenCV DLLs (Windows Only)

If executables are saved in **Debug**:

```text
Copy from: build/deps/opencv/build/x64/vc15/bin/opencv_world455d.dll
To:        build/Debug/
```

If executables are saved in **Release**:

```text
Copy from: build/deps/opencv/build/x64/vc15/bin/opencv_world455.dll
To:        build/Release/
```

---

## 🚀 Run Inference

You can run the executable files located in `build/Debug` or `build/Release` with custom arguments like this:

```bash
./image_yolo_depth ../../models/yolov8n-seg.onnx ../../models/vits_metric_indoor.onnx ../../data/indoor.jpg ../../models/coco.names
```

Or simply use the helper scripts:

```bash
./run_image.sh       # Run on image
./run_video.sh       # Run on video
```

---

## 📁 Project Structure

```
cv-cpp/
├── src/
│   ├── image_yolo_depth.cpp
│   ├── video_yolo_depth.cpp
│   └── camera_yolo_depth.cpp
├── models/                  # ONNX models for YOLO and DepthAnything
├── data/                    # Sample inputs (images, videos)
├── Depths-CPP/              # DepthAnything ONNX Runtime integration
├── YOLOs-CPP/               # YOLO ONNX Runtime integration
├── build.sh                 # Build automation script
├── run_image.sh             # Run inference on images
├── run_video.sh             # Run inference on videos
├── CMakeLists.txt
└── README.md


```

---

## Acknowledgments

- [YOLOs-CPP](https://github.com/Megvii-BaseDetection/YOLOs-CPP)
- [DepthAnything](https://github.com/isl-org/Depth-Anything)
- [OpenCV](https://opencv.org/)
- [ONNX Runtime](https://onnxruntime.ai/)
