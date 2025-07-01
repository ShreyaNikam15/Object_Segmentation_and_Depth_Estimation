#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

// Include your YOLO11 and DepthAnything detector headers
#include "YOLOs-CPP/include/det/YOLO12.hpp"      // Ensure correct path
#include "Depths-CPP/include/depth_anything.hpp" // Ensure correct path

int main()
{
    // ---- CONFIG ----
    const std::string imagePath = "C:/Users/Shrey/Desktop/c++_project/Depths-CPP/data/indoor.jpg";
    const std::string labelsPath = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/models/coco.names";
    const std::string modelPathYOLO = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/models/yolo12n.onnx";
    const std::string modelPathDepth = "C:/Users/Shrey/Desktop/c++_project/Depths-CPP/models/vits_metric_indoor.onnx";
    bool isGPU = true;    // For YOLO
    bool useCuda = false; // For DepthAnything

    // ---- Load Image ----
    cv::Mat inputImage = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (inputImage.empty())
    {
        std::cerr << "❌ Failed to load image: " << imagePath << std::endl;
        return -1;
    }

    // ---- YOLO Object Detection ----
    YOLO12Detector detector(modelPathYOLO, labelsPath, isGPU);
    std::vector<Detection> detections = detector.detect(inputImage);
    cv::Mat yoloImage = inputImage.clone();
    detector.drawBoundingBoxMask(yoloImage, detections);

    // ---- Depth Estimation ----
    DepthAnything depthEstimator(modelPathDepth, useCuda);
    cv::Mat depthMap = depthEstimator.predict(inputImage);
    if (depthMap.empty())
    {
        std::cerr << "❌ Failed to compute depth map." << std::endl;
        return -1;
    }
    // ---- Visualize Depth ----
    cv::Mat depthVis, depthColor;
    cv::normalize(depthMap, depthVis, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::applyColorMap(depthVis, depthColor, cv::COLORMAP_JET);

    // ---- Show Results ----
    cv::imshow("YOLO12 Detections", yoloImage);
    cv::imshow("Depth Map", depthColor);
    cv::waitKey(0);

    return 0;
}
