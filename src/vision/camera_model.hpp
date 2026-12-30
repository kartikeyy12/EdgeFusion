// camera_model.hpp - from a detection box in pixels to a position in metres.
//
// The camera looks along the drone's x axis at two stop signs whose places and
// size are known. A box centre gives the direction to a sign. The box height
// gives the distance: twice as far away looks half as tall.
//
// Two signs are needed. With only one, turning the drone and moving it
// sideways around the sign look the same, and the heading slowly drifts.
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <vector>

namespace vision {

constexpr int    kWidth  = 640;
constexpr int    kHeight = 480;
constexpr double kFocal  = 600.0;    // focal length in pixels

// The landmarks, in the world frame
inline const std::vector<Eigen::Vector3d> kSigns{{7.0, 1.0, 1.8}, {7.0, -1.0, 1.2}};
constexpr double kSignHeight = 0.75;                  // metres, edge to edge
constexpr int    kStopSignClass = 11;                 // index in coco.names

// How YOLOv4-tiny's boxes differ from the true outline, as a fraction of the
// sign's height. Measured with tools/calibrate_yolo.cpp.
constexpr double kHeightBias  = 0.048;     // boxes are 4.8 % too tall on average
constexpr double kCentreError = 0.012;     // random part, one sigma
constexpr double kHeightError = 0.040;

// Two pictures taken shortly after each other look nearly the same, so YOLO
// makes nearly the same mistake in both. Errors only count as independent
// after about this long. Taken from 60 s of YOLO results at 30 Hz.
constexpr double kCentreMemory = 0.30;     // seconds
constexpr double kHeightMemory = 0.25;

struct Measurement {
    Eigen::Vector3d position;      // a sign, seen from the drone (body frame)
    Eigen::Matrix3d covariance;
};

// Camera axes (right, down, forward) expressed in body axes.
inline Eigen::Matrix3d camera_to_body() {
    Eigen::Matrix3d R;
    R <<  0,  0, 1,
         -1,  0, 0,
          0, -1, 0;
    return R;
}

// Pixel position of a point given in camera axes.
inline Eigen::Vector2d project(const Eigen::Vector3d& p) {
    return {kFocal * p.x() / p.z() + kWidth / 2.0, kFocal * p.y() / p.z() + kHeight / 2.0};
}

// A sign that is partly outside the picture gives a box around the visible part
// only, with the wrong centre and size. Such boxes must not be used.
inline bool touches_edge(double x, double y, double width, double height) {
    constexpr double kMargin = 3.0;
    return x - width / 2 < kMargin || x + width / 2 > kWidth - kMargin ||
           y - height / 2 < kMargin || y + height / 2 > kHeight - kMargin;
}

// interval: seconds since the previous picture that was used.
inline Measurement measure(double box_x, double box_y, double box_height, double interval) {
    box_height /= 1.0 + kHeightBias;
    const double u = (box_x - kWidth / 2.0) / kFocal;
    const double v = (box_y - kHeight / 2.0) / kFocal;
    const double distance = kFocal * kSignHeight / box_height;
    const Eigen::Vector3d in_camera{u * distance, v * distance, distance};

    // Turn the pixel errors into metres with the derivatives of the lines above.
    const double centre_sigma = kCentreError * box_height;
    const double height_sigma = kHeightError * box_height;

    // At 30 pictures a second, several in a row share one error. Their variance
    // is raised so that together they count as one.
    const double dt = std::max(interval, 1e-3);
    const double centre_repeats = std::max(1.0, kCentreMemory / dt);
    const double height_repeats = std::max(1.0, kHeightMemory / dt);
    Eigen::Matrix3d J;
    J << distance / kFocal, 0.0,               -in_camera.x() / box_height,
         0.0,               distance / kFocal, -in_camera.y() / box_height,
         0.0,               0.0,               -distance / box_height;
    const Eigen::Vector3d variance{centre_repeats * centre_sigma * centre_sigma,
                                   centre_repeats * centre_sigma * centre_sigma,
                                   height_repeats * height_sigma * height_sigma};

    const Eigen::Matrix3d R = camera_to_body();
    return {R * in_camera,
            R * J * variance.asDiagonal() * J.transpose() * R.transpose()};
}

} // namespace vision
