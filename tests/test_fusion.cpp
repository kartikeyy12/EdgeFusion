// test_fusion.cpp - checks for the filter and the camera model.
// Run with ctest, or directly: build/test_fusion
#include "fusion/ekf.hpp"
#include "sim/trajectory.hpp"
#include "telemetry/imu_simulator.hpp"
#include "vision/camera_model.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using Eigen::Matrix3d;
using Eigen::Vector3d;
using fusion::Covariance;
using fusion::Ekf;
using fusion::ErrorState;
using fusion::ImuSample;
using fusion::Settings;
using fusion::State;
using fusion::Observation;

static int failures = 0;
#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAILED line %d: %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

constexpr std::int64_t kStep = 5'000'000;    // 200 Hz in nanoseconds

static ImuSample perfect_imu(std::int64_t ns) {
    const double t = static_cast<double>(ns) * 1e-9;
    return {ns, sim::accel_at(t), sim::gyro_at(t)};
}
static State truth_at(double t) {
    State x;
    x.position = sim::pose_at(t).position;
    x.velocity = sim::velocity_at(t);
    x.attitude = sim::pose_at(t).attitude;
    return x;
}
static Settings settings() {
    Settings s;
    s.landmarks = vision::kSigns;
    return s;
}
static Vector3d sign_from(const State& x, int sign = 0) {
    return x.attitude.conjugate() * (vision::kSigns[sign] - x.position);
}
static ErrorState difference(const State& a, const State& b) {   // a minus b
    ErrorState e;
    const Eigen::AngleAxisd turn(b.attitude.conjugate() * a.attitude);
    e << a.position - b.position, a.velocity - b.velocity, turn.axis() * turn.angle(),
         a.accel_bias - b.accel_bias, a.gyro_bias - b.gyro_bias;
    return e;
}

// A perfect IMU must reproduce the flight on its own.
static void test_perfect_imu_follows_the_flight() {
    Ekf ekf{settings(), truth_at(0)};
    for (int i = 0; i <= 200 * 30; ++i) ekf.predict(perfect_imu(i * kStep));
    CHECK((ekf.state().position - sim::pose_at(30).position).norm() < 0.01);
    CHECK((ekf.state().velocity - sim::velocity_at(30)).norm() < 0.01);
}

// Wiggle each part of the state, see how the result changes, and compare with
// the covariance the filter computes from its formulas.
static void test_uncertainty_formulas_match_numerics() {
    Settings quiet = settings();
    quiet.accel_noise = quiet.gyro_noise = quiet.accel_bias_walk = quiet.gyro_bias_walk = 0;

    State x = truth_at(8.0);
    x.accel_bias = {0.1, -0.05, 0.08};
    x.gyro_bias  = {0.01, 0.02, -0.01};
    const ImuSample a = perfect_imu(8'000'000'000), b = perfect_imu(8'000'000'000 + kStep);
    const double dt = 0.005, h = 1e-5;

    Covariance F;
    for (int i = 0; i < 15; ++i) {
        ErrorState d = ErrorState::Zero();
        d(i) = h;
        State plus = x, minus = x;
        Ekf::apply_error(plus, d);
        Ekf::apply_error(minus, -d);
        Covariance unused = Covariance::Zero();
        Ekf::propagate(plus, unused, a, b, dt, quiet);
        Ekf::propagate(minus, unused, a, b, dt, quiet);
        F.col(i) = difference(plus, minus) / (2 * h);
    }

    Covariance P = Covariance::Zero();
    for (int i = 0; i < 15; ++i) P(i, i) = 0.01 * (i + 1);
    const Covariance expected = F * P * F.transpose();
    Ekf::propagate(x, P, a, b, dt, quiet);
    CHECK((P - expected).cwiseAbs().maxCoeff() < 5e-5);
}

// A late measurement must end in the same result as one that came at once.
static void test_late_equals_on_time() {
    const std::int64_t picture = 200 * kStep + 2'000'000;    // between two samples
    Settings s = settings();
    Ekf prompt{s, truth_at(0)}, late{s, truth_at(0)};
    telemetry::ImuSimulator imu{7};
    const State then = truth_at(static_cast<double>(picture) * 1e-9);
    const Matrix3d noise = Matrix3d::Identity() * 0.01;
    const std::vector<Observation> seen{{sign_from(then, 0) + Vector3d{0.1, -0.05, 0.02}, noise},
                                        {sign_from(then, 1) + Vector3d{0.0, 0.05, -0.03}, noise}};

    for (int i = 0; i <= 218; ++i) {
        const ImuMsg m = imu.sample(i * 0.005, i * kStep);
        const ImuSample sample{m.time_ns, Vector3d{m.accel}, Vector3d{m.gyro}};
        prompt.predict(sample);
        late.predict(sample);
        if (i == 201) CHECK(prompt.update(seen, picture).applied == 2);
    }
    CHECK((prompt.state().position - late.state().position).norm() > 1e-3);   // it matters
    CHECK(late.update(seen, picture).applied == 2);
    CHECK(late.last_replay_steps() == 18);                                    // not the whole history
    CHECK(difference(prompt.state(), late.state()).norm() < 1e-9);
    CHECK((prompt.covariance() - late.covariance()).norm() < 1e-9);
}

static void test_bad_measurements_are_refused() {
    Ekf ekf{settings(), truth_at(0)};
    for (int i = 0; i <= 400; ++i) ekf.predict(perfect_imu(i * kStep));
    const State before = ekf.state();
    const Matrix3d noise = Matrix3d::Identity() * 0.01;
    const Vector3d z = sign_from(truth_at(2.0));

    CHECK(ekf.update({{z + Vector3d{0, 5, 0}, noise}}, 400 * kStep).outliers == 1);
    CHECK(ekf.update({{z, noise}}, 10 * kStep).bad_time);      // older than the history
    CHECK(ekf.update({{z, noise}}, 900 * kStep).bad_time);     // in the future
    CHECK(difference(before, ekf.state()).norm() < 1e-12);

    CHECK(ekf.update({{z, noise}}, 390 * kStep).applied == 1);
    CHECK(ekf.update({{z, noise}}, 380 * kStep).bad_time);     // out of order
}

// Lost IMU samples must not distort time.
static void test_missing_samples() {
    Ekf ekf{settings(), truth_at(0)};
    for (int i = 0; i <= 200 * 10; ++i)
        if (i % 3 != 1) ekf.predict(perfect_imu(i * kStep));
    CHECK((ekf.state().position - sim::pose_at(10).position).norm() < 0.02);
}

// Project the sign into the picture, then recover where it is.
static void test_camera_model_round_trip() {
    for (double t : {0.0, 4.0, 9.0, 17.0}) {
        const Vector3d body = sign_from(truth_at(t), 1);
        const Vector3d cam  = vision::camera_to_body().transpose() * body;
        const Eigen::Vector2d pixel = vision::project(cam);
        const double height = vision::kFocal * vision::kSignHeight / cam.z();
        const auto m = vision::measure(
            pixel.x(), pixel.y(), height * (1.0 + vision::kHeightBias), 1.0);
        CHECK((m.position - body).norm() < 1e-9);
        CHECK(m.covariance.llt().info() == Eigen::Success);
    }
}

static void test_cut_off_signs_are_recognised() {
    CHECK(!vision::touches_edge(320, 240, 70, 70));
    CHECK(vision::touches_edge(30, 240, 60, 70));
    CHECK(vision::touches_edge(612, 240, 55, 70));
    CHECK(vision::touches_edge(320, 450, 70, 60));
}

// Many pictures in quick succession must not count for more than a few apart.
static void test_repeated_pictures_add_little() {
    const Matrix3d apart = vision::measure(320, 240, 70, 1.0).covariance;
    const Matrix3d quick = vision::measure(320, 240, 70, 1.0 / 30.0).covariance;
    CHECK(std::abs(quick(0, 0) / apart(0, 0) - vision::kHeightMemory * 30.0) < 1e-6);
    CHECK(std::abs(quick(1, 1) / apart(1, 1) - vision::kCentreMemory * 30.0) < 1e-6);
}

int main() {
    test_perfect_imu_follows_the_flight();
    test_uncertainty_formulas_match_numerics();
    test_late_equals_on_time();
    test_bad_measurements_are_refused();
    test_missing_samples();
    test_camera_model_round_trip();
    test_cut_off_signs_are_recognised();
    test_repeated_pictures_add_little();
    std::puts(failures ? "fusion tests: FAILED" : "fusion tests: all passed");
    return failures ? 1 : 0;
}
