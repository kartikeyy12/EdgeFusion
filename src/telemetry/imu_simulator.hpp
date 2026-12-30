// imu_simulator.hpp - a MEMS IMU flying the path in sim/trajectory.hpp.
//
// Three kinds of error, as in a real low-cost sensor:
//   turn-on bias : a constant offset, different every time it is switched on
//   bias walk    : that offset slowly wanders
//   white noise  : independent jitter on every sample
#pragma once
#include "messages.hpp"
#include <Eigen/Dense>
#include <random>

namespace telemetry {

class ImuSimulator {
public:
    static constexpr double kPeriod = 1.0 / 200.0;    // seconds

    explicit ImuSimulator(unsigned seed = 42);

    // Sample at t seconds into the flight, stamped with time_ns.
    ImuMsg sample(double t, std::int64_t time_ns);

private:
    Eigen::Vector3d gauss(double sigma);

    std::mt19937                     rng_;
    std::normal_distribution<double> normal_{0.0, 1.0};
    Eigen::Vector3d                  accel_bias_;
    Eigen::Vector3d                  gyro_bias_;

    static constexpr double kAccelNoise      = 0.05;     // m/s^2 per sample
    static constexpr double kGyroNoise       = 0.005;    // rad/s per sample
    static constexpr double kAccelBiasWalk   = 0.001;    // per sqrt(second)
    static constexpr double kGyroBiasWalk    = 0.0001;
    static constexpr double kAccelBiasTurnOn = 0.10;
    static constexpr double kGyroBiasTurnOn  = 0.01;
};

} // namespace telemetry
