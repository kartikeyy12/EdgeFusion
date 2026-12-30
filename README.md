# EdgeFusion

A C++20 pipeline that works out where a drone is by combining a 200 Hz IMU with a 30 Hz camera. YOLOv4-tiny finds landmarks in the picture and a 15-state error-state Kalman filter turns them into a position. The threads talk over ZeroMQ, with no ROS.

The flight is simulated. The camera picture and the IMU readings are both generated from the same path, so the true position is known at every moment and the filter's error can be measured. GStreamer, YOLO, ZeroMQ and the filter run for real, in real time.

![The camera view with detections, estimate and true position](assets/flight_4.png)

## Results

**What delay compensation adds.** 100 simulated flights of 60 s each:

| Filter | Results 43 ms late, 30 Hz (laptop) | Results 85 ms late, 11 Hz (Jetson Orin Nano) |
|---|---|---|
| IMU only | 1,861 m | 1,861 m |
| Camera, delay ignored | 0.198 m | 0.947 m |
| **Camera, delay compensated** | **0.094 m** | **0.097 m** |

These are RMS position errors. `build/fusion_bench` reproduces them. It runs on simulated time with camera errors that imitate YOLO's, so the result does not depend on the speed of the computer.

**The live pipeline.** Two 60 s flights with YOLO running, on a 2-core x86 virtual machine that managed about 5 pictures a second:

| | Flight 1 | Flight 2 |
|---|---|---|
| Position error (RMS) | 0.141 m | 0.073 m |
| Worst error | 0.553 m | 0.158 m |
| Signs found per frame (2 visible) | 2.00 | 2.00 |

**Latency.** On a laptop (Ryzen 7 5800H, WSL2), YOLO on the CPU keeps up with the 30 Hz camera:

| | Mean | p50 | p95 | p99 |
|---|---|---|---|---|
| IMU sample to filter | 291 µs | 172 µs | 1,055 µs | 1,898 µs |
| Camera frame to filter, including YOLO | 42.8 ms | 41.1 ms | 63.5 ms | 73.9 ms |

An earlier version ran on a Jetson Orin Nano: 277 µs mean for the IMU path and 85.4 ms for the camera path.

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

**Knowing the detector's habits.** `calibrate_yolo` compares YOLO's boxes with the true outlines. The boxes are 4.8% too tall on average, which would place every sign about 30 cm too close, so the height is corrected. Errors are also alike in neighbouring pictures, so pictures in quick succession count for less. A sign cut off by the picture edge is not used, because its box has the wrong centre.

**The filter.** It tracks the *error* of position, velocity, attitude and the two sensor biases, three numbers each, which makes 15. The attitude itself is a quaternion.

**Late pictures.** By the time YOLO has finished, the drone has moved on. The filter keeps its last 256 states, goes back to the moment the picture was taken, corrects that state, and replays the IMU samples received since. This takes about 40 to 50 µs.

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
- signs cut off by the picture edge are recognised
- pictures in quick succession count for less

## Limits

- The flight, the camera picture and the IMU noise are simulated. Drawn signs on a plain background are easier to detect than real ones.
- The YOLO corrections were measured on these drawn signs. Real signs and another camera need their own calibration.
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
| `tools/calibrate_yolo.cpp` | measures how YOLO's boxes differ from the truth |
| `tests/` | filter tests |
