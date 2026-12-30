// calibrate_yolo.cpp - how far off are YOLO's boxes?
//
//   calibrate_yolo [pictures]
//
// Draws the signs from random positions, so not along the test flight, and
// compares each box with the true outline. The results are the constants in
// vision/camera_model.hpp. Run from the project folder.
#include "sim/scene.hpp"
#include "vision/camera_model.hpp"
#include "vision/detector.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {
struct Statistics {
    double sum{0}, squares{0};
    long   n{0};
    void   add(double x) { sum += x; squares += x * x; ++n; }
    double mean() const { return sum / static_cast<double>(n); }
    double spread() const { return std::sqrt(squares / static_cast<double>(n) - mean() * mean()); }
};
} // namespace

int main(int argc, char** argv) {
    const int pictures = argc > 1 ? std::atoi(argv[1]) : 400;
    vision::YoloDetector detector{"models/yolov4-tiny.cfg", "models/yolov4-tiny.weights",
                                  "models/coco.names"};
    sim::Scene scene;
    std::mt19937 rng{2026};
    const auto between = [&](double a, double b) {
        return std::uniform_real_distribution<double>(a, b)(rng);
    };

    Statistics x, y, height;
    long visible = 0;
    for (int i = 0; i < pictures; ++i) {
        const sim::Pose pose{
            {between(-1.5, 1.5), between(-1.0, 1.0), between(1.1, 1.9)},
            Eigen::AngleAxisd(between(-0.15, 0.15), Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(between(-0.08, 0.08), Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(between(-0.10, 0.10), Eigen::Vector3d::UnitX())};
        const auto detections = detector.detect(scene.render(pose));
        for (const Eigen::Vector3d& sign : vision::kSigns) {
            const Eigen::Vector3d c = vision::camera_to_body().transpose() *
                (pose.attitude.conjugate() * (sign - pose.position));
            const Eigen::Vector2d p = vision::project(c);
            const double h = vision::kFocal * vision::kSignHeight / c.z();
            if (p.x() < h || p.x() > vision::kWidth - h || p.y() < h || p.y() > vision::kHeight - h) continue;
            ++visible;
            for (const auto& d : detections) {
                if (d.class_id != vision::kStopSignClass || std::hypot(d.cx - p.x(), d.cy - p.y()) > h / 2) continue;
                x.add((d.cx - p.x()) / h);
                y.add((d.cy - p.y()) / h);
                height.add(d.height / h - 1.0);
                break;
            }
        }
    }
    std::printf("%ld of %ld visible signs found\n\n", height.n, visible);
    std::printf("in %% of the sign's height     average    spread\n");
    std::printf("  box centre, sideways     %+8.2f  %8.2f\n", 100 * x.mean(), 100 * x.spread());
    std::printf("  box centre, up-down      %+8.2f  %8.2f\n", 100 * y.mean(), 100 * y.spread());
    std::printf("  box height               %+8.2f  %8.2f\n", 100 * height.mean(), 100 * height.spread());
    return 0;
}
