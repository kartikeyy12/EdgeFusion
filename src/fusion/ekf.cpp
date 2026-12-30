#include "fusion/ekf.hpp"

#include <algorithm>
#include <cmath>

namespace fusion {
namespace {

constexpr double kGravity = 9.81;

// Where each item starts in the 15-number error vector.
constexpr int kPos = 0, kVel = 3, kAtt = 6, kAccBias = 9, kGyroBias = 12;

// skew(a) * b is the cross product of a and b.
Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d S;
    S <<    0, -v.z(),  v.y(),
         v.z(),      0, -v.x(),
        -v.y(),  v.x(),      0;
    return S;
}

Eigen::Quaterniond small_rotation(const Eigen::Vector3d& angle) {
    const double size = angle.norm();
    if (size < 1e-12) return Eigen::Quaterniond::Identity();
    return Eigen::Quaterniond(Eigen::AngleAxisd(size, angle / size));
}

double seconds(std::int64_t ns) { return static_cast<double>(ns) * 1e-9; }

} // namespace

Ekf::Ekf(const Settings& settings, const State& start)
    : settings_{settings}, x_{start}, P_{Covariance::Zero()}
{
    const auto set = [&](int at, double sigma) {
        P_.diagonal().segment<3>(at).setConstant(sigma * sigma);
    };
    set(kPos,      settings.initial_position);
    set(kVel,      settings.initial_velocity);
    set(kAtt,      settings.initial_attitude);
    set(kAccBias,  settings.initial_accel_bias);
    set(kGyroBias, settings.initial_gyro_bias);
}

// Move the state forward by dt, using the average of two neighbouring samples.
void Ekf::propagate(State& x, Covariance& P, const ImuSample& from,
                    const ImuSample& to, double dt, const Settings& s) {
    const Eigen::Vector3d accel = 0.5 * (from.accel + to.accel) - x.accel_bias;
    const Eigen::Vector3d gyro  = 0.5 * (from.gyro  + to.gyro)  - x.gyro_bias;
    const Eigen::Matrix3d R     = (x.attitude * small_rotation(0.5 * dt * gyro)).toRotationMatrix();
    const Eigen::Vector3d accel_world = R * accel - Eigen::Vector3d{0.0, 0.0, kGravity};

    x.position += x.velocity * dt + 0.5 * accel_world * dt * dt;
    x.velocity += accel_world * dt;
    x.attitude  = (x.attitude * small_rotation(gyro * dt)).normalized();

    // F says how today's errors turn into tomorrow's. The attitude terms
    // matter most: a small tilt error makes gravity leak into the horizontal
    // acceleration, which is the main source of drift.
    Covariance F = Covariance::Identity();
    F.block<3, 3>(kPos, kVel)      =  Eigen::Matrix3d::Identity() * dt;
    F.block<3, 3>(kVel, kAtt)      = -R * skew(accel) * dt;
    F.block<3, 3>(kVel, kAccBias)  = -R * dt;
    F.block<3, 3>(kAtt, kAtt)      =  small_rotation(-gyro * dt).toRotationMatrix();
    F.block<3, 3>(kAtt, kGyroBias) = -Eigen::Matrix3d::Identity() * dt;

    P = F * P * F.transpose();

    const auto add = [&](int at, double sigma) {
        P.diagonal().segment<3>(at).array() += sigma * sigma;
    };
    add(kVel,      s.accel_noise * dt);
    add(kAtt,      s.gyro_noise * dt);
    add(kAccBias,  s.accel_bias_walk * std::sqrt(dt));
    add(kGyroBias, s.gyro_bias_walk * std::sqrt(dt));
}

void Ekf::apply_error(State& x, const ErrorState& e) {
    x.position   += e.segment<3>(kPos);
    x.velocity   += e.segment<3>(kVel);
    x.attitude    = (x.attitude * small_rotation(e.segment<3>(kAtt))).normalized();
    x.accel_bias += e.segment<3>(kAccBias);
    x.gyro_bias  += e.segment<3>(kGyroBias);
}

void Ekf::push(const ImuSample& sample) {
    history_[head_] = {sample, x_, P_};
    head_ = (head_ + 1) % kHistory;
    if (count_ < kHistory) ++count_;
}

void Ekf::predict(const ImuSample& sample) {
    if (count_ > 0) {
        const ImuSample& previous = entry(0).imu;
        if (sample.time_ns <= previous.time_ns) return;
        propagate(x_, P_, previous, sample,
                  seconds(sample.time_ns - previous.time_ns), settings_);
    }
    push(sample);
}

// One Kalman correction. Returns false if no landmark fits the observation.
bool Ekf::correct(State& x, Covariance& P, const Observation& seen) const {
    using Jacobian = Eigen::Matrix<double, 3, 15>;

    const Eigen::Matrix3d Rt = x.attitude.conjugate().toRotationMatrix();
    double          best = settings_.outlier_limit;
    bool            found = false;
    Jacobian        H;
    Eigen::Vector3d residual;
    Eigen::Matrix3d S_inv;

    for (const Eigen::Vector3d& landmark : settings_.landmarks) {
        const Eigen::Vector3d expected = Rt * (landmark - x.position);
        const Eigen::Vector3d r = seen.position - expected;

        // How the expected measurement changes with position and attitude.
        Jacobian h = Jacobian::Zero();
        h.block<3, 3>(0, kPos) = -Rt;
        h.block<3, 3>(0, kAtt) = skew(expected);

        const Eigen::Matrix3d inverse = (h * P * h.transpose() + seen.noise).inverse();
        const double distance = r.dot(inverse * r);
        if (distance < best) {
            best = distance;
            found = true;
            H = h;
            residual = r;
            S_inv = inverse;
        }
    }
    if (!found) return false;

    const Eigen::Matrix<double, 15, 3> K = P * H.transpose() * S_inv;
    apply_error(x, K * residual);

    // Joseph form: keeps P symmetric and positive despite rounding.
    const Covariance A = Covariance::Identity() - K * H;
    P = A * P * A.transpose() + K * seen.noise * K.transpose();
    return true;
}

UpdateResult Ekf::update(const std::vector<Observation>& seen, std::int64_t time_ns) {
    UpdateResult result;
    replay_steps_ = 0;

    // A picture up to one IMU period ahead is applied to the newest state.
    const std::int64_t newest = count_ > 0 ? entry(0).imu.time_ns : INT64_MIN;
    if (count_ == 0 || time_ns > newest + 5'000'000) {
        result.bad_time = true;
        return result;
    }
    time_ns = std::min(time_ns, newest);

    // Find the last saved state at or before the picture.
    int age = 0;
    while (age < count_ && entry(age).imu.time_ns > time_ns) ++age;
    if (age == count_ || entry(age).imu.time_ns < last_update_ns_) {
        result.bad_time = true;
        return result;
    }

    State      x = entry(age).x;
    Covariance P = entry(age).P;
    const std::int64_t start_ns = entry(age).imu.time_ns;

    // Move from the saved state to the exact time of the picture.
    if (time_ns > start_ns)
        propagate(x, P, entry(age).imu, entry(age - 1).imu,
                  seconds(time_ns - start_ns), settings_);

    for (const Observation& one : seen)
        correct(x, P, one) ? ++result.applied : ++result.outliers;
    if (result.applied == 0) return result;
    last_update_ns_ = time_ns;

    // Replay the IMU samples received since, correcting the saved states too.
    if (time_ns == start_ns) {
        entry(age).x = x;
        entry(age).P = P;
    }
    std::int64_t t = time_ns;
    for (int i = age - 1; i >= 0; --i) {
        propagate(x, P, entry(i + 1).imu, entry(i).imu,
                  seconds(entry(i).imu.time_ns - t), settings_);
        t = entry(i).imu.time_ns;
        entry(i).x = x;
        entry(i).P = P;
        ++replay_steps_;
    }
    x_ = x;
    P_ = P;
    return result;
}

} // namespace fusion
