#include <opencv2/opencv.hpp>
#include "seg/YOLO8Seg.hpp"
#include "depth_anything.hpp"
#include <iostream>
#include <filesystem>

int main(int argc, char *argv[])
{
    if (argc < 5)
    {
        std::cerr << "Usage: " << argv[0] << " <yolo_model.onnx> <depth_model.onnx> <image_or_folder> <labels_path> [output_dir]" << std::endl;
        return -1;
    }

    std::string yoloModelPath = argv[1];
    std::string depthModelPath = argv[2];
    std::string inputPath = argv[3];
    std::string labelsPath = argv[4];
    std::string outputDir = (argc > 5) ? argv[5] : "./output_yolo_depth";

    std::filesystem::create_directories(outputDir);

    bool useGPU = false;
    YOLOv8SegDetector segmentor(yoloModelPath, labelsPath, useGPU);
    DepthAnything depthEstimator(depthModelPath, useGPU);

    std::vector<std::string> imagePaths;
    if (std::filesystem::is_directory(inputPath))
    {
        for (const auto &entry : std::filesystem::directory_iterator(inputPath))
        {
            std::string ext = entry.path().extension().string();
            if (entry.is_regular_file() && (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp"))
            {
                imagePaths.push_back(entry.path().string());
            }
        }
    }
    else
    {
        imagePaths.push_back(inputPath);
    }

    if (imagePaths.empty())
    {
        std::cerr << "No images found to process." << std::endl;
        return -1;
    }

    std::vector<std::string> classNames = utils::getClassNames(labelsPath);
    std::vector<cv::Scalar> classColors = utils::generateColors(classNames);

    for (const auto &imagePath : imagePaths)
    {
        std::cout << "Processing: " << imagePath << std::endl;
        cv::Mat inputImage = cv::imread(imagePath);
        if (inputImage.empty())
        {
            std::cerr << "Failed to load image: " << imagePath << std::endl;
            continue;
        }

        auto results = segmentor.segment(inputImage, 0.25f, 0.45f);
        cv::Mat depthMap = depthEstimator.predict(inputImage);
        cv::Mat segOutput = inputImage.clone();

        for (const auto &det : results)
        {
            cv::Rect boxRect(det.box.x, det.box.y, det.box.width, det.box.height);
            boxRect &= cv::Rect(0, 0, depthMap.cols, depthMap.rows);
            if (boxRect.area() <= 0 || det.mask.empty())
                continue;

            cv::Mat depthROI = depthMap(boxRect);

            cv::Mat mask_gray;
            if (det.mask.channels() == 3)
                cv::cvtColor(det.mask, mask_gray, cv::COLOR_BGR2GRAY);
            else
                mask_gray = det.mask.clone();

            mask_gray = mask_gray(boxRect);

            cv::Mat mask_binary;
            cv::threshold(mask_gray, mask_binary, 127, 255, cv::THRESH_BINARY);
            cv::Scalar meanDepth = cv::mean(depthROI, mask_binary);

            // float centerDepth = depthMap.at<float>(
            //     boxRect.y + boxRect.height / 2,
            //     boxRect.x + boxRect.width / 2);

            cv::Point centerPoint(boxRect.x + boxRect.width / 2, boxRect.y + boxRect.height / 2);
            cv::Scalar color = classColors[det.classId % classColors.size()];
            cv::circle(segOutput, centerPoint, 4, color, -1);

            std::string label = segmentor.getClassNames()[det.classId] +
                                //" | C: " + std::to_string(centerDepth).substr(0, 4) + "m" +
                                " | M: " + std::to_string(meanDepth[0]).substr(0, 4) + "m";

            cv::Mat colored_mask;
            cv::cvtColor(mask_binary, colored_mask, cv::COLOR_GRAY2BGR);
            colored_mask.setTo(color, mask_binary);
            cv::Mat roiBlend = segOutput(boxRect);
            cv::addWeighted(roiBlend, 1.0, colored_mask, 0.5f, 0, roiBlend);

            int baseLine = 0;
            auto labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            int top = std::max(boxRect.y, labelSize.height + 5);
            cv::rectangle(segOutput, cv::Point(boxRect.x, top - labelSize.height - 5),
                          cv::Point(boxRect.x + labelSize.width + 5, top),
                          color, cv::FILLED);
            cv::putText(segOutput, label, cv::Point(boxRect.x, boxRect.y - 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
        }

        cv::Mat depthVis;
        cv::normalize(depthMap, depthVis, 0, 255, cv::NORM_MINMAX, CV_8U);
        cv::applyColorMap(depthVis, depthVis, cv::COLORMAP_JET);

        auto stem = std::filesystem::path(imagePath).stem().string();
        cv::imwrite(outputDir + "/" + stem + "_segdepth.jpg", segOutput);
        cv::imwrite(outputDir + "/" + stem + "_depth.jpg", depthVis);

        if (imagePaths.size() == 1)
        {
            cv::imshow("Segmentation + Depth", segOutput);
            cv::imshow("Depth Map", depthVis);
            cv::waitKey(0);
        }
    }

    std::cout << "✅ Completed " << imagePaths.size() << " image(s)." << std::endl;
    return 0;
}
