#include <opencv2/opencv.hpp>
#include "seg/YOLO8Seg.hpp"
#include "depth_anything.hpp"
#include <iostream>
#include <filesystem>
#include <chrono>
#include <iomanip>
#include <sstream>
int main(int argc, char *argv[])
{
    if (argc < 5)
    {
        std::cerr << "Usage: " << argv[0] << " <yolo_model.onnx> <depth_model.onnx> <video_path> <labels_path> [output_dir]" << std::endl;
        return -1;
    }
    std::string yoloModelPath = argv[1];
    std::string depthModelPath = argv[2];
    std::string videoPath = argv[3];
    std::string labelsPath = argv[4];
    std::string outputDir = (argc > 5) ? argv[5] : "./output_yolo_depth";
    std::filesystem::create_directories(outputDir);
    // std::string videoPath = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/data/walk.mp4";
    // std::string outputPath = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/data/walk_output.mp4";
    // const std::string labelsPath = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/models/coco.names";
    // const std::string modelPathYOLO = "C:/Users/Shrey/Desktop/c++_project/YOLOs-CPP/models/yolov8n-seg.onnx";
    // const std::string modelPathDepth = "C:/Users/Shrey/Desktop/c++_project/Depths-CPP/models/vits_metric_indoor.onnx";
    bool useGPU = false;

    // Initialize modules
    YOLOv8SegDetector segmentor(yoloModelPath, labelsPath, useGPU);
    DepthAnything depthEstimator(depthModelPath, useGPU);

    // Load class names and colors once
    std::vector<std::string> classNames = utils::getClassNames(labelsPath);
    std::vector<cv::Scalar> classColors = utils::generateColors(classNames);

    cv::VideoCapture cap(videoPath);
    if (!cap.isOpened())
    {
        std::cerr << "❌ Error: Couldn't open input video: " << videoPath << std::endl;
        return -1;
    }

    int width = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    int fps = cap.get(cv::CAP_PROP_FPS);
    // Generate a timestamp
    auto now = std::chrono::system_clock::now();
    std::time_t now_time = std::chrono::system_clock::to_time_t(now);
    std::tm *local_tm = std::localtime(&now_time);

    std::ostringstream timestampStream;
    timestampStream << std::put_time(local_tm, "%Y%m%d_%H%M%S");
    std::string timestamp = timestampStream.str();

    // Output video path with timestamp
    std::string outputVideoPath = outputDir + "/yolo_depth_output_" + timestamp + ".mp4";
    cv::VideoWriter writer(outputVideoPath, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, cv::Size(width * 2, height));

    cv::Mat frame;
    while (cap.read(frame))
    {
        std::vector<Segmentation> results = segmentor.segment(frame, 0.25f, 0.45f);
        cv::Mat segOutput = frame.clone();
        cv::Mat depthMap = depthEstimator.predict(frame);

        for (const auto &det : results)
        {
            cv::Rect boxRect(det.box.x, det.box.y, det.box.width, det.box.height);
            boxRect &= cv::Rect(0, 0, frame.cols, frame.rows); // Clamp to frame size

            if (!det.mask.empty())
            {
                // Resize mask to frame size
                cv::Mat resizedMask;
                cv::resize(det.mask, resizedMask, frame.size());

                // Convert to grayscale
                cv::Mat mask_gray;
                if (resizedMask.channels() == 3)
                    cv::cvtColor(resizedMask, mask_gray, cv::COLOR_BGR2GRAY);
                else
                    mask_gray = resizedMask;

                // Extract mask ROI
                cv::Mat maskROI = mask_gray(boxRect);

                // Threshold to binary mask
                cv::Mat mask_binary;
                cv::threshold(maskROI, mask_binary, 127, 255, cv::THRESH_BINARY);

                // Extract depth ROI
                cv::Mat depthROI = depthMap(boxRect);

                // Make sure sizes match
                if (depthROI.size() != mask_binary.size())
                {
                    std::cerr << "⚠️ Skipping object due to size mismatch." << std::endl;
                    continue;
                }

                // Compute mean depth
                cv::Scalar meanDepth = cv::mean(depthROI, mask_binary);

                // Clamp center point
                // float centerDepth = depthMap.at<float>(
                // boxRect.y + boxRect.height / 2,
                // boxRect.x + boxRect.width / 2);
                cv::Point centerPoint(
                    boxRect.x + boxRect.width / 2,
                    boxRect.y + boxRect.height / 2);

                // Draw center point
                cv::Scalar color = classColors[det.classId % classColors.size()];
                cv::circle(segOutput, centerPoint, 4, color, -1);

                // Create label
                std::string label = segmentor.getClassNames()[det.classId] +
                                    // " | C: " + std::to_string(centerDepth).substr(0, 4) + "m" +
                                    " | M: " + std::to_string(meanDepth[0]).substr(0, 4) + "m";

                std::cout << "Object: " << label << std::endl;

                // Color the mask
                cv::Mat colored_mask;
                cv::cvtColor(mask_binary, colored_mask, cv::COLOR_GRAY2BGR);
                colored_mask.setTo(color, mask_binary);

                // Blend mask into output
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

                cv::putText(segOutput, label, cv::Point(boxRect.x, boxRect.y - 5),
                            cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(255, 255, 255), thickness);
            }
        }

        // Process depth map visualization
        cv::Mat depthVis;
        cv::normalize(depthMap, depthVis, 0, 255, cv::NORM_MINMAX, CV_8U);
        cv::applyColorMap(depthVis, depthVis, cv::COLORMAP_JET);
        cv::resize(depthVis, depthVis, frame.size());

        // Combine side-by-side
        cv::Mat combined;
        cv::hconcat(segOutput, depthVis, combined);

        writer.write(combined);
        cv::imshow("YOLO + Depth", combined);
        if (cv::waitKey(1) == 'q')
            break;
    }

    cap.release();
    writer.release();
    cv::destroyAllWindows();
    return 0;
}
