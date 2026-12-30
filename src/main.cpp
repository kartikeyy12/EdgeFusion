// main.cpp - three threads around one filter.
//
//   camera thread   draws the view of the simulated drone 30 times a second;
//                   GStreamer hands each frame to YOLO on its own thread
//   IMU thread      200 samples a second from the same flight
//   fusion thread   receives both over ZeroMQ and runs the filter
//
// Usage: telemetry_pipeline [--seconds N] [--frames FOLDER] [--models FOLDER]
#include "fusion/ekf.hpp"
#include "ipc/publisher.hpp"
#include "ipc/subscriber.hpp"
#include "messages.hpp"
#include "sim/scene.hpp"
#include "sim/trajectory.hpp"
#include "telemetry/imu_simulator.hpp"
#include "telemetry/latency_tracker.hpp"
#include "vision/camera_model.hpp"
#include "vision/detector.hpp"
#include "vision/gst_pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_shutdown{false};
void on_signal(int) noexcept { g_shutdown.store(true); }

constexpr auto kImuPeriod = std::chrono::microseconds{5'000};
constexpr auto kCamPeriod = std::chrono::microseconds{33'333};

struct Options {
    double      seconds{30.0};
    std::string frames;
    std::string models{"models"};
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        const std::string name = argv[i];
        const char* value = i + 1 < argc ? argv[i + 1] : nullptr;
        if      (value && name == "--seconds") o.seconds = std::atof(value);
        else if (value && name == "--frames")  o.frames  = value;
        else if (value && name == "--models")  o.models  = value;
        else {
            std::printf("usage: %s [--seconds N] [--frames FOLDER] [--models FOLDER]\n", argv[0]);
            std::exit(2);
        }
    }
    return o;
}

// Root-mean-square position error against the true flight.
struct PositionError {
    double sum{0}, worst{0};
    long   n{0};
    void add(const Eigen::Vector3d& estimate, const Eigen::Vector3d& truth) {
        const double e = (estimate - truth).norm();
        sum += e * e;
        worst = std::max(worst, e);
        ++n;
    }
    double rms() const { return n ? std::sqrt(sum / static_cast<double>(n)) : 0.0; }
};

void text(cv::Mat& image, const std::string& line, int y, cv::Scalar colour) {
    cv::putText(image, line, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 3, cv::LINE_AA);
    cv::putText(image, line, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv::LINE_AA);
}

template <class... Args>
std::string format(const char* pattern, Args... args) {
    char buffer[160];
    std::snprintf(buffer, sizeof(buffer), pattern, args...);
    return buffer;
}

} // namespace

int main(int argc, char** argv) {
    const Options options = parse(argc, argv);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    const std::string weights = options.models + "/yolov4-tiny.weights";
    if (!std::filesystem::exists(weights)) {
        std::fprintf(stderr, "%s is missing. The README has the download command.\n", weights.c_str());
        return 1;
    }
    vision::YoloDetector detector{options.models + "/yolov4-tiny.cfg", weights,
                                  options.models + "/coco.names"};
    detector.detect(cv::Mat::zeros(vision::kHeight, vision::kWidth, CV_8UC3));   // warm up

    if (!options.frames.empty()) std::filesystem::create_directories(options.frames);

    zmq::context_t ctx{1};
    telemetry::LatencyTracker imu_latency  {"IMU sample to filter", 200'000};
    telemetry::LatencyTracker frame_latency{"Camera frame to filter, including YOLO", 20'000};
    telemetry::LatencyTracker box_latency  {"YOLO result to filter", 20'000};

    // The flight starts here. Every thread derives its position from this time.
    const std::int64_t start_ns = now_ns() + 500'000'000;
    const auto flight_time = [&](std::int64_t ns) { return static_cast<double>(ns - start_ns) * 1e-9; };

    std::mutex      shared_mutex;
    Eigen::Vector3d shared_position{sim::pose_at(0).position};     // newest estimate

    std::atomic<long> frames_drawn{0}, frames_processed{0}, imu_sent{0};
    long signs_found = 0, saved = 0;          // used by the YOLO thread only

    // ------------------------------------------------------- camera and YOLO
    std::thread camera_thread([&] {
        ipc::Publisher publisher{ctx, "ipc:///tmp/vision_feed", 1};

        const auto on_frame = [&](const cv::Mat& frame, std::int64_t capture_ns) {
            VisionMsg message{};
            message.capture_ns = capture_ns;
            const auto detections = detector.detect(frame);
            for (const auto& d : detections)
                if (d.class_id == vision::kStopSignClass && message.count < kMaxBoxes) {
                    float* box = message.box[message.count++];
                    box[0] = d.cx; box[1] = d.cy; box[2] = d.width; box[3] = d.height;
                }
            message.send_ns = now_ns();
            publisher.send("vision", std::as_bytes(std::span{&message, 1}));
            signs_found += message.count;
            const long n = ++frames_processed;

            if (options.frames.empty() || n % 25 != 0 || saved >= 10) return;
            Eigen::Vector3d estimate;
            {
                std::lock_guard lock{shared_mutex};
                estimate = shared_position;
            }
            const std::int64_t    now   = now_ns();
            const Eigen::Vector3d truth = sim::pose_at(flight_time(now)).position;
            cv::Mat view = frame.clone();
            for (const auto& d : detections) {
                cv::rectangle(view, d.box, {0, 255, 255}, 2);
                cv::putText(view, format("%.0f%%", d.confidence * 100.0f), {d.box.x, d.box.y - 6},
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
            }
            text(view, format("estimate  x %6.2f  y %6.2f  z %6.2f m", estimate.x(), estimate.y(), estimate.z()), 25, {120, 255, 120});
            text(view, format("true      x %6.2f  y %6.2f  z %6.2f m", truth.x(), truth.y(), truth.z()), 47, {255, 255, 255});
            text(view, format("error %.0f cm    signs found %d    frame age %.0f ms",
                              (estimate - truth).norm() * 100.0, message.count,
                              static_cast<double>(now - capture_ns) * 1e-6), vision::kHeight - 14, {120, 220, 255});
            cv::imwrite(options.frames + format("/pipeline_frame_%02ld.png", saved++), view);
        };

        // The one-frame queue drops old frames while YOLO is busy.
        vision::GstPipeline pipeline{
            "appsrc name=camera is-live=true format=time "
            "caps=video/x-raw,format=BGR,width=640,height=480,framerate=30/1 ! "
            "queue leaky=downstream max-size-buffers=1 ! appsink name=app_sink",
            "app_sink", on_frame};
        if (!pipeline.start()) { g_shutdown = true; return; }

        sim::Scene scene;
        auto next = std::chrono::steady_clock::now();
        while (!g_shutdown) {
            const std::int64_t capture_ns = now_ns();
            if (pipeline.push_frame(scene.render(sim::pose_at(flight_time(capture_ns))), capture_ns))
                ++frames_drawn;
            next += kCamPeriod;
            std::this_thread::sleep_until(next);
        }
        pipeline.stop();
    });

    // ------------------------------------------------------------------- IMU
    std::thread imu_thread([&] {
        ipc::Publisher          publisher{ctx, "ipc:///tmp/telemetry_feed", 1000};
        telemetry::ImuSimulator imu;
        auto next = std::chrono::steady_clock::now();
        while (!g_shutdown) {
            const std::int64_t t = now_ns();
            const ImuMsg message = imu.sample(flight_time(t), t);
            publisher.send("imu", std::as_bytes(std::span{&message, 1}));
            ++imu_sent;
            next += kImuPeriod;                 // no slow drift of the rate
            std::this_thread::sleep_until(next);
        }
    });

    // ---------------------------------------------------------------- fusion
    PositionError fused_error, imu_only_error;
    long imu_received = 0, applied = 0, outliers = 0, at_edge = 0, bad_time = 0;
    std::thread fusion_thread([&] {
        ipc::Subscriber vision{ctx, "ipc:///tmp/vision_feed", 1};
        ipc::Subscriber imu   {ctx, "ipc:///tmp/telemetry_feed", 1000};

        fusion::Settings settings;
        settings.landmarks = vision::kSigns;
        fusion::State start;
        start.position = sim::pose_at(0).position;
        fusion::Ekf ekf{settings, start};
        fusion::Ekf imu_only{settings, start};          // the same, without a camera

        std::int64_t previous_picture_ns = 0;
        ipc::poll_two(vision, imu, [&](std::string_view topic, std::span<const std::byte> data) {
            if (topic == "imu") {
                const auto m = unpack<ImuMsg>(data);
                if (!m) return;
                imu_latency.record_since(m->time_ns);
                ++imu_received;
                const fusion::ImuSample sample{m->time_ns, Eigen::Vector3d{m->accel}, Eigen::Vector3d{m->gyro}};
                ekf.predict(sample);
                imu_only.predict(sample);

                const double t = flight_time(m->time_ns);
                if (t > 0.0) {
                    const Eigen::Vector3d truth = sim::pose_at(t).position;
                    fused_error.add(ekf.state().position, truth);
                    imu_only_error.add(imu_only.state().position, truth);
                }
                std::lock_guard lock{shared_mutex};
                shared_position = ekf.state().position;
            } else if (topic == "vision") {
                const auto m = unpack<VisionMsg>(data);
                if (!m) return;
                box_latency.record_since(m->send_ns);
                frame_latency.record_since(m->capture_ns);
                const double interval = static_cast<double>(m->capture_ns - previous_picture_ns) * 1e-9;
                std::vector<fusion::Observation> seen;
                for (int i = 0; i < m->count; ++i) {
                    if (vision::touches_edge(m->box[i][0], m->box[i][1], m->box[i][2], m->box[i][3])) {
                        ++at_edge;
                        continue;
                    }
                    const auto z = vision::measure(m->box[i][0], m->box[i][1], m->box[i][3], interval);
                    seen.push_back({z.position, z.covariance});
                }
                if (seen.empty()) return;       // nothing seen, nothing to correct
                const auto result = ekf.update(seen, m->capture_ns);
                if (result.applied > 0) previous_picture_ns = m->capture_ns;
                applied  += result.applied;
                outliers += result.outliers;
                bad_time += result.bad_time;
            }
        }, g_shutdown);
    });

    while (!g_shutdown && flight_time(now_ns()) < options.seconds)
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
    g_shutdown = true;
    camera_thread.join();
    imu_thread.join();
    fusion_thread.join();

    imu_latency.report();
    box_latency.report();
    frame_latency.report();

    std::printf("Flight of %.0f s\n", options.seconds);
    std::printf("  IMU samples     %ld sent, %ld received\n", imu_sent.load(), imu_received);
    std::printf("  Camera frames   %ld drawn, %ld through YOLO, %.2f signs found per frame\n",
                frames_drawn.load(), frames_processed.load(),
                frames_processed ? static_cast<double>(signs_found) / static_cast<double>(frames_processed) : 0.0);
    std::printf("  Detections      %ld used, %ld cut off by the picture edge, %ld outliers\n",
                applied, at_edge, outliers);
    std::printf("                  %ld pictures with an unusable time\n", bad_time);
    std::printf("  Position error  %.3f m RMS, %.3f m worst   (IMU alone: %.1f m RMS)\n",
                fused_error.rms(), fused_error.worst, imu_only_error.rms());
    return 0;
}
