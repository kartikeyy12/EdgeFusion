# EdgeFusion

A C++20 pipeline that works out where a drone is by combining a 200 Hz IMU with a 30 Hz camera. YOLOv4-tiny finds landmarks in the picture and a 15-state error-state Kalman filter turns them into a position. The threads talk over ZeroMQ, with no ROS.

The flight is simulated. The camera picture and the IMU readings are both generated from the same path, so the true position is known at every moment and the filter's error can be measured. GStreamer, YOLO, ZeroMQ and the filter run for real, in real time.

![The camera view with detections, estimate and true position](assets/flight_4.png)

## Results

**What delay compensation adds.** 100 simulated flights of 60 s, with camera results arriving 85 ms late, as measured on a Jetson Orin Nano:

| Filter | Position error (RMS) | Worst | Attitude error |
|---|---|---|---|
| IMU only | 1,861 m | 10,638 m | 34.7° |
| Camera, delay ignored | 0.733 m | 2.558 m | 5.6° |
| **Camera, delay compensated** | **0.097 m** | **0.540 m** | **0.7°** |

`build/fusion_bench` reproduces this table. It uses simulated time and camera noise measured from YOLO, so it does not depend on the speed of the computer.

**The live pipeline.** Two 60 s flights on a 2-core x86 virtual machine, where YOLO took about 0.3 s per frame:

| | Flight 1 | Flight 2 |
|---|---|---|
| Position error (RMS) | 0.141 m | 0.105 m |
| Worst error | 0.379 m | 0.339 m |
| Frames through YOLO | 218 | 209 |
| Signs found per frame (2 visible) | 2.00 | 2.00 |

**Latency on the Jetson Orin Nano.** Measured with the previous version, not yet repeated with this one:

| | Mean | p50 | p95 | p99 |
|---|---|---|---|---|
| IMU sample to filter | 277 µs | 206 µs | 639 µs | 1,802 µs |
| Camera frame to filter, YOLO on the CPU | 85.4 ms | 83.7 ms | 98.0 ms | 112.4 ms |

## How it works

```
             one simulated flight (sim/trajectory.hpp)
                 │                          │
          view at 30 Hz              accel, gyro at 200 Hz
                 │                          │
        GStreamer appsrc → appsink     bias and noise added
                 │                          │
            YOLOv4-tiny                     │
                 │                          │
          ZeroMQ, newest only        ZeroMQ, every sample
                 └────────────┬─────────────┘
                        Kalman filter
                 position, velocity, attitude,
                   accelerometer and gyro bias
```

**From a box to metres.** The landmarks are two stop signs of known size and place. The centre of a box gives the direction to the sign. Its height gives the distance, because a sign twice as far away looks half as tall. Two signs are needed: with one, turning the drone and moving it sideways around the sign look the same, and the heading drifts.

**The filter.** It tracks the *error* of position, velocity, attitude and the two sensor biases, three numbers each, which makes 15. The attitude itself is a quaternion.

**Late pictures.** By the time YOLO has finished, the drone has moved on. The filter keeps its last 256 states, goes back to the moment the picture was taken, corrects that state, and replays the IMU samples received since. This takes about 50 µs.

**One clock.** Camera and IMU times both come from the system's monotonic clock. Without that, "the moment the picture was taken" means nothing to the filter.

**Two kinds of queue.** The camera queue holds one message, since only the newest picture matters. The IMU queue holds 1,000, since a lost sample is lost motion.

## Build and run

Ubuntu 22.04 or newer. OpenCV must be version 4, because version 5 no longer reads Darknet models.

```bash
git clone https://github.com/kartikeyy12/edgefusion.git
cd edgefusion

sudo apt install cmake g++ libeigen3-dev libopencv-dev libzmq3-dev cppzmq-dev \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev gstreamer1.0-plugins-base
# On a Jetson: bash jetson_setup.sh

wget -O models/yolov4-tiny.weights \
  https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights

cmake -S . -B build && cmake --build build -j

ctest --test-dir build                                    # filter tests
build/fusion_bench                                        # accuracy table
build/telemetry_pipeline --seconds 60 --frames frames     # live flight
```

To test only the filter, without GStreamer, OpenCV and ZeroMQ: `cmake -S . -B build -DBUILD_PIPELINE=OFF`.

`./deploy.sh <JETSON_IP>` cross-compiles for ARM64 and copies the program to a Jetson.

## Tests

`tests/test_fusion.cpp` checks that

- a perfect IMU reproduces the flight
- the filter's uncertainty formulas match numerical derivatives
- a measurement that arrives late gives exactly the same result as one that arrives at once
- outliers and measurements with an impossible time are refused
- missing IMU samples do not distort time
- the camera model recovers the position it was given

## Limits

- The flight, the camera picture and the IMU noise are simulated. Drawn signs on a plain background are easier to detect than real ones.
- The filter needs to know where the landmarks are. It does not build a map.
- After several seconds without a camera, the drift is large enough to confuse the two signs.
- YOLO runs on the CPU and is by far the slowest step.
- A real IMU and camera would also need calibration: lens distortion, and the position of the camera relative to the IMU.

## Files

| Path | Contents |
|---|---|
| `src/fusion/` | the Kalman filter |
| `src/vision/` | GStreamer pipeline, YOLO, camera model |
| `src/telemetry/` | IMU simulator, latency statistics |
| `src/sim/` | the flight and the drawn camera view |
| `src/ipc/` | ZeroMQ publisher and subscriber |
| `src/main.cpp` | the three threads |
| `tools/fusion_bench.cpp` | accuracy benchmark |
| `tests/` | filter tests |
