// scene.hpp - draws what the drone's camera sees at a given pose: a horizon
// and the stop signs, in correct perspective.
#pragma once
#include "sim/trajectory.hpp"
#include <opencv2/core.hpp>

namespace sim {

class Scene {
public:
    Scene();
    cv::Mat render(const Pose& pose);     // BGR, 640 x 480

private:
    cv::Mat sign_, sign_mask_, noise_;
    cv::RNG rng_{1};
};

} // namespace sim
