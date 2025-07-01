#!/bin/bash
set -e

CURRENT_DIR=$(cd "$(dirname "$0")"; pwd)
BUILD_DIR="${CURRENT_DIR}/build"
DEPS_DIR="${BUILD_DIR}/deps"

# Versions
OPENCV_VERSION="4.5.5"
ONNXRUNTIME_VERSION="1.17.1"
ONNXRUNTIME_GPU=0  # set to 1 if you want GPU

# Detect platform
platform="$(uname -s)"
architecture="$(uname -m)"

case "$platform" in
    Darwin*)
        PLATFORM="osx"
        ;;
    Linux*)
        PLATFORM="linux"
        ;;
    MINGW32_NT*|MINGW64_NT*|MSYS_NT*)
        PLATFORM="win"
        ;;
    *)
        echo "❌ Unsupported platform: $platform"
        exit 1
        ;;
esac

case "$architecture" in
    x86_64)
        ARCH="x64"
        ;;
    aarch64|arm64)
        ARCH="arm64"
        ;;
    *)
        echo "❌ Unsupported architecture: $architecture"
        exit 1
        ;;
esac

echo "📦 Platform: $PLATFORM | Arch: $ARCH | ONNX Runtime: $([[ $ONNXRUNTIME_GPU -eq 1 ]] && echo "GPU" || echo "CPU")"

mkdir -p "${DEPS_DIR}"
cd "${DEPS_DIR}"

# ----------------------------
# ✅ OpenCV for Windows (.exe auto-extract)
# ----------------------------
OPENCV_EXE="opencv-${OPENCV_VERSION}-vc14_vc15.exe"
OPENCV_EXE_URL="https://github.com/opencv/opencv/releases/download/${OPENCV_VERSION}/${OPENCV_EXE}"
OPENCV_EXE_PATH="${DEPS_DIR}/${OPENCV_EXE}"
OPENCV_EXTRACT_DIR="${DEPS_DIR}/opencv_extracted"
OPENCV_DIR="${DEPS_DIR}/opencv"

if [[ "$PLATFORM" == "win" && ! -d "${OPENCV_DIR}" ]]; then
    echo "⬇️  Downloading OpenCV EXE..."
    curl -L -o "${OPENCV_EXE_PATH}" "${OPENCV_EXE_URL}"

    echo "📦 Extracting OpenCV EXE..."
    mkdir -p "${OPENCV_EXTRACT_DIR}"
    WIN_EXE_PATH=$(cygpath -w "$OPENCV_EXE_PATH")
    WIN_EXTRACT_PATH=$(cygpath -w "$OPENCV_EXTRACT_DIR")

    powershell.exe -Command "Start-Process -FilePath '${WIN_EXE_PATH}' -ArgumentList '/S', '/D=${WIN_EXTRACT_PATH}' -Wait"

    sleep 5
    EXTRACTED_SUBDIR=$(find "$OPENCV_EXTRACT_DIR" -maxdepth 1 -type d -name "opencv*" | head -n 1)
    if [[ -d "$EXTRACTED_SUBDIR" ]]; then
        mv "$EXTRACTED_SUBDIR" "$OPENCV_DIR"
        echo "✅ OpenCV extracted to: $OPENCV_DIR"
    else
        echo "❌ Failed to locate extracted OpenCV directory."
        exit 1
    fi

    rm -f "$OPENCV_EXE_PATH"
fi

# ----------------------------
# ✅ ONNX Runtime (.tgz as in your previous version)
# ----------------------------
# ----------------------------
# ----------------------------
# ✅ ONNX Runtime (TGZ for Linux/macOS, ZIP for Windows)
# ----------------------------
if [ ${ONNXRUNTIME_GPU} == 1 ]; then
    ONNXRUNTIME_PATH="onnxruntime-${PLATFORM}-${ARCH}-gpu-${ONNXRUNTIME_VERSION}"
else
    ONNXRUNTIME_PATH="onnxruntime-${PLATFORM}-${ARCH}-${ONNXRUNTIME_VERSION}"
fi

if [ ! -d "${DEPS_DIR}/onnxruntime" ]; then
    if [[ "$PLATFORM" == "win" ]]; then
        ORT_ZIP="${ONNXRUNTIME_PATH}.zip"
        echo "⬇️  Downloading ONNX Runtime ZIP for Windows..."
        curl -L -o "$ORT_ZIP" "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/${ORT_ZIP}"
        unzip -q "$ORT_ZIP"
        rm "$ORT_ZIP"

        # Find and move extracted dir
        EXTRACTED_ORT_DIR=$(find . -maxdepth 1 -type d -name "onnxruntime-*-${ONNXRUNTIME_VERSION}")
        if [[ -d "$EXTRACTED_ORT_DIR" ]]; then
            mv "$EXTRACTED_ORT_DIR" "${DEPS_DIR}/onnxruntime"
        else
            echo "❌ Failed to locate extracted ONNX Runtime directory."
            exit 1
        fi
    else
        ORT_TGZ="${ONNXRUNTIME_PATH}.tgz"
        echo "⬇️  Downloading ONNX Runtime TGZ for Unix..."
        curl -L -O "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/${ORT_TGZ}"
        tar -xzf "$ORT_TGZ"
        rm "$ORT_TGZ"

        mv "$ONNXRUNTIME_PATH" "${DEPS_DIR}/onnxruntime"
    fi
fi

ONNXRUNTIME_DIR="${DEPS_DIR}/onnxruntime"


# ----------------------------
# Build the Project
# ----------------------------
echo "🛠️  Building project..."

cd "$CURRENT_DIR"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake .. \
    -DOpenCV_DIR="${DEPS_DIR}/opencv/build/x64/vc15/lib" \
    -DONNXRUNTIME_DIR="${DEPS_DIR}/onnxruntime" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native"

cmake --build .

echo "✅ Build complete!"
