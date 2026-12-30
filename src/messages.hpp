// messages.hpp - what travels over ZeroMQ between the threads.
//
// All times are std::chrono::steady_clock in nanoseconds, so camera and IMU
// can be compared directly.
#pragma once
#include <chrono>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>

inline std::int64_t now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct ImuMsg {
    std::int64_t time_ns;      // when the sample was taken
    double       accel[3];     // m/s^2, body frame, includes gravity
    double       gyro[3];      // rad/s, body frame
};

constexpr int kMaxBoxes = 4;

struct VisionMsg {
    std::int64_t capture_ns;             // when the camera took the frame
    std::int64_t send_ns;                // when YOLO had finished
    std::int32_t count;                  // how many signs were found, may be 0
    float        box[kMaxBoxes][4];      // centre x, centre y, width, height in pixels
};

// Copy a message out of raw bytes. Empty if the size does not match.
template <class T>
std::optional<T> unpack(std::span<const std::byte> bytes) {
    if (bytes.size() != sizeof(T)) return std::nullopt;
    T msg;
    std::memcpy(&msg, bytes.data(), sizeof(T));
    return msg;
}
