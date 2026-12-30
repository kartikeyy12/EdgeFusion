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
#include <vector>

namespace vision {

constexpr int    kWidth  = 640;
constexpr int    kHeight = 480;
constexpr double kFocal  = 600.0;    // focal length in pixels

// The landmarks, in the world frame
inline const std::vector<Eigen::Vector3d> kSigns{{7.0, 1.0, 1.8}, {7.0, -1.0, 1.2}};
constexpr double kSignHeight = 0.75;                  // metres, edge to edge
constexpr int    kStopSignClass = 11;                 // index in coco.names

// Accuracy of a YOLOv4-tiny box, as a fraction of its height. Measured on
// rendered signs between 30 and 200 pixels tall.
constexpr double kCentreError = 0.015;
constexpr double kHeightError = 0.04;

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

inline Measurement measure(double box_x, double box_y, double box_height) {
    const double u = (box_x - kWidth / 2.0) / kFocal;
    const double v = (box_y - kHeight / 2.0) / kFocal;
    const double distance = kFocal * kSignHeight / box_height;
    const Eigen::Vector3d in_camera{u * distance, v * distance, distance};

    // Turn the pixel errors into metres with the derivatives of the lines above.
    const double centre_sigma = kCentreError * box_height + 0.5;
    const double height_sigma = kHeightError * box_height + 0.5;
    Eigen::Matrix3d J;
    J << distance / kFocal, 0.0,               -in_camera.x() / box_height,
         0.0,               distance / kFocal, -in_camera.y() / box_height,
         0.0,               0.0,               -distance / box_height;
    const Eigen::Vector3d variance{centre_sigma * centre_sigma,
                                   centre_sigma * centre_sigma,
                                   height_sigma * height_sigma};

    const Eigen::Matrix3d R = camera_to_body();
    return {R * in_camera,
            R * J * variance.asDiagonal() * J.transpose() * R.transpose()};
}

} // namespace vision
