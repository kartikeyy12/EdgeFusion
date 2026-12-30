// trajectory.hpp - the simulated flight.
//
// Both sensors are derived from this one flight: the camera draws what the
// drone would see and the IMU reports what it would feel. That is what makes
// the two streams describe the same motion, and it gives a known true
// position to compare the filter against.
//
// World frame: x forward, y left, z up, in metres. Same axes for the body.
#pragma once
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace sim {

constexpr double kGravity = 9.81;

struct Pose {
    Eigen::Vector3d    position;
    Eigen::Quaterniond attitude;    // body to world
};

// Pose t seconds after take-off. The motion fades in over 3 s, so the flight
// starts at rest and level.
inline Pose pose_at(double t) {
    const double s    = std::clamp(t / 3.0, 0.0, 1.0);
    const double fade = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);

    const Eigen::Vector3d position{
        fade * 1.2 * std::sin(0.60 * t),
        fade * 1.0 * std::sin(0.80 * t),
        1.5 + fade * 0.4 * std::sin(1.10 * t)};

    const double roll  = fade * 0.10 * std::sin(0.90 * t);
    const double pitch = fade * 0.08 * std::sin(0.70 * t);
    const double yaw   = fade * 0.15 * std::sin(0.50 * t);
    const Eigen::Quaterniond attitude =
        Eigen::AngleAxisd(yaw,   Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(roll,  Eigen::Vector3d::UnitX());
    return {position, attitude};
}

inline Eigen::Vector3d velocity_at(double t) {
    constexpr double h = 1e-4;
    return (pose_at(t + h).position - pose_at(t - h).position) / (2.0 * h);
}

// What a perfect accelerometer measures: acceleration plus the push against
// gravity, seen from the tilted body.
inline Eigen::Vector3d accel_at(double t) {
    constexpr double h = 1e-3;
    const Eigen::Vector3d a =
        (pose_at(t + h).position - 2.0 * pose_at(t).position + pose_at(t - h).position) / (h * h);
    return pose_at(t).attitude.conjugate() * (a + Eigen::Vector3d{0.0, 0.0, kGravity});
}

// What a perfect gyroscope measures: rotation rate about the body axes.
inline Eigen::Vector3d gyro_at(double t) {
    constexpr double h = 1e-4;
    const Eigen::AngleAxisd turn(pose_at(t - h).attitude.conjugate() * pose_at(t + h).attitude);
    return turn.axis() * turn.angle() / (2.0 * h);
}

} // namespace sim
