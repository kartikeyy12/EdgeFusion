// ekf.hpp - error-state extended Kalman filter for IMU and camera.
//
// WHAT IT ESTIMATES
//   position, velocity, attitude, accelerometer bias, gyroscope bias
//
//   The uncertainty has 15 numbers per row: 3 for each of the five items. The
//   attitude itself is a quaternion (4 numbers), but its error is a small
//   rotation about three axes, so 3 are enough. Tracking the error instead of
//   the quaternion keeps the covariance matrix well behaved.
//
// LATE CAMERA MEASUREMENTS
//   By the time YOLO has found the signs, the drone has moved on. So the filter
//   keeps its last 256 states. A camera measurement is applied to the state at
//   the moment the picture was taken, and the IMU samples received since then
//   are replayed on top of it.
#pragma once
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <vector>

namespace fusion {

struct ImuSample {
    std::int64_t    time_ns{0};
    Eigen::Vector3d accel{Eigen::Vector3d::Zero()};
    Eigen::Vector3d gyro{Eigen::Vector3d::Zero()};
};

struct State {
    Eigen::Vector3d    position{Eigen::Vector3d::Zero()};
    Eigen::Vector3d    velocity{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond attitude{Eigen::Quaterniond::Identity()};   // body to world
    Eigen::Vector3d    accel_bias{Eigen::Vector3d::Zero()};
    Eigen::Vector3d    gyro_bias{Eigen::Vector3d::Zero()};
};

using Covariance = Eigen::Matrix<double, 15, 15>;
using ErrorState = Eigen::Matrix<double, 15, 1>;

struct Settings {
    std::vector<Eigen::Vector3d> landmarks;     // known positions, world frame

    // A correct measurement exceeds this once in 1,000 times (chi-squared, 3
    // degrees of freedom). Anything above it is thrown away as an outlier.
    double outlier_limit{16.27};

    // IMU noise. The first two are per sample, the walks per square root second.
    double accel_noise{0.05};
    double gyro_noise{0.005};
    double accel_bias_walk{0.001};
    double gyro_bias_walk{0.0001};

    // How wrong the starting values may be (one sigma).
    double initial_position{0.05};
    double initial_velocity{0.05};
    double initial_attitude{0.02};
    double initial_accel_bias{0.10};
    double initial_gyro_bias{0.01};
};

// A landmark's position seen from the drone (body frame, metres).
struct Observation {
    Eigen::Vector3d position;
    Eigen::Matrix3d noise;
};

struct UpdateResult {
    int  applied{0};
    int  outliers{0};        // disagreed too much with every landmark
    bool bad_time{false};    // older than the history, or out of order
};

class Ekf {
public:
    Ekf(const Settings& settings, const State& start);

    // Advance to this IMU sample. The time step comes from the timestamps.
    void predict(const ImuSample& sample);

    // Correct with everything seen in the picture taken at time_ns. Each
    // observation is matched to the landmark that fits it best.
    UpdateResult update(const std::vector<Observation>& seen, std::int64_t time_ns);

    const State&      state()      const noexcept { return x_; }
    const Covariance& covariance() const noexcept { return P_; }
    int               last_replay_steps() const noexcept { return replay_steps_; }

    // The two halves of the filter, public so the tests can check them.
    static void propagate(State& x, Covariance& P, const ImuSample& from,
                          const ImuSample& to, double dt, const Settings& s);
    static void apply_error(State& x, const ErrorState& error);

private:
    static constexpr int kHistory = 256;      // 1.28 s at 200 Hz

    struct Entry {
        ImuSample  imu;
        State      x;
        Covariance P;
    };

    Entry& entry(int age) noexcept {          // 0 = newest
        return history_[(head_ - 1 - age + 2 * kHistory) % kHistory];
    }
    void push(const ImuSample& sample);
    bool correct(State& x, Covariance& P, const Observation& seen) const;

    Settings   settings_;
    State      x_;
    Covariance P_;

    std::array<Entry, kHistory> history_;
    int          head_{0};
    int          count_{0};
    int          replay_steps_{0};
    std::int64_t last_update_ns_{INT64_MIN};
};

} // namespace fusion
