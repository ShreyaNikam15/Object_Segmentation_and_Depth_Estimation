#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include "det/YOLO12.hpp"     // Ensure correct path
#include "depth_anything.hpp" // Include your DepthAnything wrapper

int main()
{
    // Paths
    const std::string labelsPath = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/models/coco.names";
    const std::string modelPathYOLO = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/models/yolo12n.onnx";
    const std::string modelPathDepth = "C:/Users/Shrey/Desktop/c++_project/Depths-CPP/models/vits_metric_indoor.onnx";
    bool useGPU = false; // Set to true if GPU build available

    // Initialize detectors
    YOLO12Detector yoloDetector(modelPathYOLO, labelsPath, useGPU);
    DepthAnything depthEstimator(modelPathDepth, useGPU);

    // Open camera
    cv::VideoCapture cap(0); // Use default webcam (Windows: 0, Linux: /dev/video0)
    if (!cap.isOpened())
    {
        std::cerr << "Error: Could not open the camera!" << std::endl;
        return -1;
    }

    // Set camera properties (optional)
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    cap.set(cv::CAP_PROP_FPS, 30);

    while (true)
    {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty())
            break;

        // 1. Run YOLO detection
        std::vector<Detection> detections = yoloDetector.detect(frame);
        cv::Mat frameDet = frame.clone();
        yoloDetector.drawBoundingBoxMask(frameDet, detections);

        // 2. Run depth estimation
        cv::Mat depthMap = depthEstimator.predict(frame);
        cv::Mat depthVis;
        cv::normalize(depthMap, depthVis, 0, 255, cv::NORM_MINMAX, CV_8U);
        cv::applyColorMap(depthVis, depthVis, cv::COLORMAP_JET);

        // 3. Display side-by-side
        cv::Mat combined;
        cv::resize(depthVis, depthVis, frameDet.size());
        cv::hconcat(frameDet, depthVis, combined);
        cv::imshow("YOLOv12 + DepthAnything [Press 'q' to quit]", combined);

        if (cv::waitKey(1) == 'q')
            break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
