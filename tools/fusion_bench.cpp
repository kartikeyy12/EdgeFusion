// fusion_bench.cpp - how accurate is the filter, and what does each part add?
//
//   fusion_bench [flights] [camera latency in ms] [camera rate in Hz]
//
// Flies the same path many times with different sensor noise and compares
//   IMU only           no camera at all
//   delay ignored      camera results are treated as if they were current
//   delay compensated  the filter goes back to when the picture was taken
//
// Runs on simulated time with camera noise as measured from YOLO, so the
// result is the same on every computer.
#include "fusion/ekf.hpp"
#include "sim/trajectory.hpp"
#include "telemetry/imu_simulator.hpp"
#include "vision/camera_model.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>

using Eigen::Vector3d;

namespace {

constexpr double kSeconds = 60.0;

struct Error {
    double position{0}, velocity{0}, attitude{0}, worst{0}, nees{0};
    long   n{0};

    void add(const fusion::Ekf& ekf, double t) {
        const auto& x    = ekf.state();
        const auto  true_pose = sim::pose_at(t);
        const Vector3d dp = x.position - true_pose.position;
        const Vector3d dv = x.velocity - sim::velocity_at(t);
        position += dp.squaredNorm();
        velocity += dv.squaredNorm();
        attitude += std::pow(x.attitude.angularDistance(true_pose.attitude), 2);
        worst     = std::max(worst, dp.norm());
        nees     += dp.dot(ekf.covariance().topLeftCorner<3, 3>().inverse() * dp);
        ++n;
    }
    void print(const char* name) const {
        const double N = static_cast<double>(n);
        std::printf("%-20s %9.3f m %9.3f m %9.3f m/s %8.2f deg %8.1f\n", name,
                    std::sqrt(position / N), worst, std::sqrt(velocity / N),
                    std::sqrt(attitude / N) * 180.0 / 3.14159265, nees / N);
    }
};

struct Waiting { std::int64_t taken, ready; std::vector<fusion::Observation> seen; };

} // namespace

int main(int argc, char** argv) {
    const int    flights = argc > 1 ? std::atoi(argv[1]) : 100;
    const double latency = (argc > 2 ? std::atof(argv[2]) : 85.0) * 1e-3;
    const double rate    = argc > 3 ? std::atof(argv[3]) : 11.0;

    Error imu_only, ignored, compensated;
    double update_us = 0;
    long   updates = 0, refused = 0, boxes = 0;

    for (int flight = 0; flight < flights; ++flight) {
        fusion::Settings s;
        s.landmarks = vision::kSigns;
        fusion::State start;
        start.position = sim::pose_at(0).position;
        // Ignoring the delay makes good measurements look wrong, so that filter
        // may not throw any away. Otherwise it would reject nearly all of them.
        fusion::Settings keep_all = s;
        keep_all.outlier_limit = 1e9;
        fusion::Ekf a{s, start}, b{keep_all, start}, c{s, start};

        telemetry::ImuSimulator imu{static_cast<unsigned>(flight + 1)};
        std::mt19937 rng{static_cast<unsigned>(flight + 1000)};
        std::normal_distribution<double> gauss;
        std::deque<Waiting> queue;
        double next_picture = 0.1;

        for (int i = 0; i <= static_cast<int>(kSeconds * 200); ++i) {
            const double       t  = i * 0.005;
            const std::int64_t ns = static_cast<std::int64_t>(i) * 5'000'000;
            const ImuMsg msg = imu.sample(t, ns);
            const fusion::ImuSample sample{ns, Vector3d{msg.accel}, Vector3d{msg.gyro}};
            a.predict(sample); b.predict(sample); c.predict(sample);

            if (t >= next_picture) {
                // Pictures are taken at any moment, not only at an IMU sample.
                const auto pose = sim::pose_at(next_picture);
                Waiting w{std::llround(next_picture * 1e9), 0, {}};
                w.ready = w.taken + std::llround(latency * 1e9);
                for (const Vector3d& sign : vision::kSigns) {
                    const Vector3d cam = vision::camera_to_body().transpose() *
                        (pose.attitude.conjugate() * (sign - pose.position));
                    const Eigen::Vector2d px = vision::project(cam);
                    if (px.x() < 0 || px.x() > vision::kWidth || px.y() < 0 || px.y() > vision::kHeight) continue;
                    const double h  = vision::kFocal * vision::kSignHeight / cam.z();
                    const double sc = vision::kCentreError * h + 0.5, sh = vision::kHeightError * h + 0.5;
                    const double u = px.x() + sc * gauss(rng), v = px.y() + sc * gauss(rng);
                    const auto   m = vision::measure(u, v, h + sh * gauss(rng));
                    w.seen.push_back({m.position, m.covariance});
                }
                queue.push_back(w);
                next_picture += 1.0 / rate;
            }
            while (!queue.empty() && queue.front().ready <= ns) {
                const auto w = queue.front();
                queue.pop_front();
                b.update(w.seen, ns);
                const auto t0 = std::chrono::steady_clock::now();
                const auto result = c.update(w.seen, w.taken);
                update_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                ++updates;
                refused += result.outliers;
                boxes   += static_cast<long>(w.seen.size());
            }
            if (t >= 3.0) { imu_only.add(a, t); ignored.add(b, t); compensated.add(c, t); }
        }
    }

    std::printf("%d flights of %.0f s, camera %.0f Hz, results %.0f ms late\n\n",
                flights, kSeconds, rate, latency * 1e3);
    std::printf("%-20s %11s %11s %13s %12s %8s\n", "", "position", "worst", "velocity", "attitude", "NEES");
    imu_only.print("IMU only");
    ignored.print("delay ignored");
    compensated.print("delay compensated");
    std::printf("\nerrors are RMS over all flights; NEES should be close to 3 (3 position axes)\n");
    std::printf("thrown away as outliers: %ld of %ld detections\n", refused, boxes);
    std::printf("one compensated update takes %.1f us\n", update_us / static_cast<double>(updates));
    return 0;
}
