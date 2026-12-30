#include "telemetry/imu_simulator.hpp"
#include "sim/trajectory.hpp"
#include <cmath>

namespace telemetry {

ImuSimulator::ImuSimulator(unsigned seed)
    : rng_{seed}, accel_bias_{gauss(kAccelBiasTurnOn)}, gyro_bias_{gauss(kGyroBiasTurnOn)} {}

Eigen::Vector3d ImuSimulator::gauss(double sigma) {
    const double x = normal_(rng_), y = normal_(rng_), z = normal_(rng_);
    return sigma * Eigen::Vector3d{x, y, z};
}

ImuMsg ImuSimulator::sample(double t, std::int64_t time_ns) {
    accel_bias_ += gauss(kAccelBiasWalk * std::sqrt(kPeriod));
    gyro_bias_  += gauss(kGyroBiasWalk  * std::sqrt(kPeriod));

    const Eigen::Vector3d accel = sim::accel_at(t) + accel_bias_ + gauss(kAccelNoise);
    const Eigen::Vector3d gyro  = sim::gyro_at(t)  + gyro_bias_  + gauss(kGyroNoise);

    ImuMsg msg{};
    msg.time_ns = time_ns;
    Eigen::Map<Eigen::Vector3d>(msg.accel) = accel;
    Eigen::Map<Eigen::Vector3d>(msg.gyro)  = gyro;
    return msg;
}

} // namespace telemetry
