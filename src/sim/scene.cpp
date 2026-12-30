#include "sim/scene.hpp"
#include "vision/camera_model.hpp"
#include <opencv2/imgproc.hpp>
#include <vector>

namespace sim {
namespace {

constexpr int kTexture = 256;     // pixels across the sign's picture

// A stop sign: white octagon, red octagon inside, white lettering.
void draw_sign(cv::Mat& picture, cv::Mat& mask) {
    const auto octagon = [](double scale) {
        std::vector<cv::Point> corners;
        const double radius = scale * kTexture / 2.0 / std::cos(CV_PI / 8.0);
        for (int i = 0; i < 8; ++i) {
            const double angle = CV_PI / 8.0 + i * CV_PI / 4.0;
            corners.emplace_back(cvRound(kTexture / 2.0 + radius * std::cos(angle)),
                                 cvRound(kTexture / 2.0 + radius * std::sin(angle)));
        }
        return corners;
    };
    mask = cv::Mat::zeros(kTexture, kTexture, CV_8U);
    cv::fillConvexPoly(mask, octagon(1.0), 255);
    picture = cv::Mat(kTexture, kTexture, CV_8UC3, cv::Scalar::all(255));
    cv::fillConvexPoly(picture, octagon(0.94), {40, 30, 190});

    constexpr double kScale = 2.6;
    constexpr int    kThick = 11;
    int  baseline = 0;
    const cv::Size text = cv::getTextSize("STOP", cv::FONT_HERSHEY_DUPLEX, kScale, kThick, &baseline);
    cv::putText(picture, "STOP", {(kTexture - text.width) / 2, (kTexture + text.height) / 2},
                cv::FONT_HERSHEY_DUPLEX, kScale, {255, 255, 255}, kThick, cv::LINE_AA);
}

} // namespace

Scene::Scene() { draw_sign(sign_, sign_mask_); }

cv::Mat Scene::render(const Pose& pose) {
    const Eigen::Matrix3d to_camera =
        vision::camera_to_body().transpose() * pose.attitude.conjugate().toRotationMatrix();

    // Sky and ground, split at the horizon.
    cv::Mat frame(vision::kHeight, vision::kWidth, CV_8UC3, cv::Scalar{205, 190, 175});
    const auto horizon = [&](double y) {
        const Eigen::Vector2d p = vision::project(to_camera * Eigen::Vector3d{100.0, y, 0.0});
        return cv::Point{cvRound(p.x()), cvRound(p.y())};
    };
    const std::vector<cv::Point> ground{horizon(100), horizon(-100), {4000, 3000}, {-4000, 3000}};
    cv::fillConvexPoly(frame, ground, {90, 115, 105});

    // Each sign faces the drone's starting point.
    const double half = vision::kSignHeight / 2.0;
    const cv::Point2f picture_corners[4] = {
        {0, 0}, {kTexture, 0}, {kTexture, kTexture}, {0, kTexture}};
    for (const Eigen::Vector3d& centre : vision::kSigns) {
        const Eigen::Vector3d corners[4] = {
            {0, half, half}, {0, -half, half}, {0, -half, -half}, {0, half, -half}};
        cv::Point2f on_screen[4];
        bool in_front = true;
        for (int i = 0; i < 4; ++i) {
            const Eigen::Vector3d c = to_camera * (centre + corners[i] - pose.position);
            in_front = in_front && c.z() > 0.5;
            const Eigen::Vector2d p = vision::project(c);
            on_screen[i] = {static_cast<float>(p.x()), static_cast<float>(p.y())};
        }
        if (!in_front) continue;
        const cv::Mat H = cv::getPerspectiveTransform(picture_corners, on_screen);
        cv::Mat picture, mask;
        cv::warpPerspective(sign_, picture, H, frame.size(), cv::INTER_AREA);
        cv::warpPerspective(sign_mask_, mask, H, frame.size(), cv::INTER_AREA);
        picture.copyTo(frame, mask > 127);
    }

    // Sensor noise
    noise_.create(frame.size(), CV_16SC3);
    rng_.fill(noise_, cv::RNG::NORMAL, 0, 4);
    cv::add(frame, noise_, frame, cv::noArray(), CV_8UC3);
    return frame;
}

} // namespace sim
