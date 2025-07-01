#include <opencv2/opencv.hpp>
#include "seg/YOLO8Seg.hpp"   // Correct path to YOLOv8SegDetector
#include "depth_anything.hpp" // Correct path to DepthAnything
#include <iostream>

int main(int argc, char *argv[])
{
    if (argc < 4)
    {
        std::cerr << "Usage: " << argv[0] << " <YOLOv8_seg.onnx> <DepthAnything.onnx> <image_path> [output_dir]" << std::endl;
        return -1;
    }
    std::string modelPathYOLO = argv[1];
    std::string modelPathDepth = argv[2];
    std::string imagePath = argv[3];
    std::string outputDir = (argc >= 5) ? argv[4] : "./output";
    // ---- File paths ----
    const std::string imagePath = "C:/Users/Shrey/Desktop/c++_project/Depths-CPP/data/indoor.jpg";
    const std::string labelsPath = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/models/coco.names";
    const std::string modelPathYOLO = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/models/yolov8n-seg.onnx";
    const std::string modelPathDepth = "C:/Users/Shrey/Desktop/c++_project/Depths-CPP/models/vits_metric_indoor.onnx";
    bool useGPU = false;

    // ---- Load image ----
    cv::Mat inputImage = cv::imread(imagePath);
    if (inputImage.empty())
    {
        std::cerr << "❌ Image not found: " << imagePath << std::endl;
        return -1;
    }

    // ---- Init models ----
    YOLOv8SegDetector segmentor(modelPathYOLO, labelsPath, useGPU);
    DepthAnything depthEstimator(modelPathDepth, useGPU);

    // ---- Run segmentation + detection ----
    std::vector<Segmentation> results = segmentor.segment(inputImage, 0.25f, 0.45f);

    // ---- Draw both masks + boxes ----
    cv::Mat segOutput = inputImage.clone();
    // segmentor.drawSegmentationsAndBoxes(segOutput, results);

    // ---- Depth estimation ----
    cv::Mat depthMap = depthEstimator.predict(inputImage);
    for (const auto &det : results)
    {
        // Clamp bounding box to image bounds
        cv::Rect boxRect(det.box.x, det.box.y, det.box.width, det.box.height);
        boxRect &= cv::Rect(0, 0, depthMap.cols, depthMap.rows);

        // Extract corresponding region from depth map
        cv::Mat depthROI = depthMap(boxRect);

        // --- Handle the mask ---
        if (!det.mask.empty())
        {
            // Convert to single channel if needed
            cv::Mat mask_gray;
            if (det.mask.channels() == 3)
                cv::cvtColor(det.mask, mask_gray, cv::COLOR_BGR2GRAY);
            else
                mask_gray = det.mask.clone();

            // Clamp the mask to the box region
            mask_gray = mask_gray(boxRect);
            std::vector<cv::Scalar> classColors;
            std::vector<std::string> classNames;
            classNames = utils::getClassNames(labelsPath);
            classColors = utils::generateColors(classNames);
            cv::Scalar color = classColors[det.classId % classColors.size()];
            // Threshold to binary
            cv::Mat mask_binary;
            cv::threshold(mask_gray, mask_binary, 127, 255, cv::THRESH_BINARY);

            // Compute mean depth only over masked area
            cv::Scalar meanDepth = cv::mean(depthROI, mask_binary);

            // Compute center depth (at center of bounding box)
            float centerDepth = depthMap.at<float>(
                boxRect.y + boxRect.height / 2,
                boxRect.x + boxRect.width / 2);
            cv::Point centerPoint(
                boxRect.x + boxRect.width / 2,
                boxRect.y + boxRect.height / 2);
            cv::circle(segOutput, centerPoint, 4, color, -1);
            // Create label with both depths
            std::string label = segmentor.getClassNames()[det.classId] +
                                " | C: " + std::to_string(centerDepth).substr(0, 4) + "m" +
                                " | M: " + std::to_string(meanDepth[0]).substr(0, 4) + "m";

            // Debug print
            std::cout << "Object: " << label << std::endl;

            // Create a colored version of the mask
            cv::Mat colored_mask;
            cv::cvtColor(mask_binary, colored_mask, cv::COLOR_GRAY2BGR);
            colored_mask.setTo(color, mask_binary);

            // Blend the colored mask into the segmentation output
            cv::Mat roiBlend = segOutput(boxRect);
            cv::addWeighted(roiBlend, 1.0, colored_mask, 0.5f, 0, roiBlend);

            // Draw label background
            int baseLine = 0;
            double fontScale = 0.5;
            int thickness = 1;
            cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseLine);
            int top = std::max(boxRect.y, labelSize.height + 5);

            cv::rectangle(segOutput,
                          cv::Point(boxRect.x, top - labelSize.height - 5),
                          cv::Point(boxRect.x + labelSize.width + 5, top),
                          color, cv::FILLED);

            // Draw the text
            cv::putText(segOutput, label, cv::Point(boxRect.x, boxRect.y - 5),
                        cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(255, 255, 255), thickness);
        }
    }

    cv::Mat depthVis;
    cv::normalize(depthMap, depthVis, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::applyColorMap(depthVis, depthVis, cv::COLORMAP_JET);

    // ---- Display results ----
    cv::imshow("YOLOv8 Segmentation + Boxes", segOutput);
    cv::imshow("Depth Map", depthVis);
    cv::imwrite("output/segmentation_result.jpg", segOutput);
    cv::imwrite("output/depth_map.jpg", depthVis);

    cv::waitKey(0);
    return 0;
}
