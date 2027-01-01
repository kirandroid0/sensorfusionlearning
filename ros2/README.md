# ROS 2 node

A thin layer over the live filter in
[`stage09_1_live_filter.py`](../stages/stage09_ros2/stage09_1_live_filter.py).
Written for ROS 2 Lyrical. It needs NumPy, but no SciPy or Matplotlib.

## Build

In a terminal with ROS 2 (on Windows: `wsl -d Ubuntu-26.04`):

```bash
source /opt/ros/lyrical/setup.bash
cd path/to/this/repository/ros2      # Windows drives are under /mnt/c
colcon build
source install/setup.bash
```

Build it inside the repository, as here: the nodes use its code. After building
elsewhere, set `SENSOR_FUSION_ROOT` to the repository's folder.

## Replay a recorded drive

This needs the raw PPC data of Stage 8 in `data/raw/ppc`.

```bash
ros2 launch vehicle_localisation replay.launch.py drive:=tokyo/run2 rate:=5.0
```

RViz shows the filter in blue and the true path in green. The error is printed at
the end. `--show-args` lists the other options; `rviz:=false` runs without a window.

## Use it on a car

```bash
ros2 run vehicle_localisation localisation_node --ros-args \
    --params-file src/vehicle_localisation/config/xsens_mti10.yaml
```

| Topic | Type | |
| --- | --- | --- |
| `imu/data` in | `sensor_msgs/Imu` | 100 Hz; axes forward, left, up; gravity included |
| `gps/fix` in | `sensor_msgs/NavSatFix` | about 1 Hz; up to 1 s late |
| `odometry/filtered` out | `nav_msgs/Odometry` | x east, y north, heading, speed, yaw rate |
| `diagnostics` out | `diagnostic_msgs/DiagnosticArray` | what became of each fix |
| `map` to `base_link` out | transform | off with `publish_tf:=false` |

- **Both inputs need stamps of when they were measured, from the same clock.**
- **The IMU's axes must match the car's.** The node does not rotate them.
- Put your gyroscope's noise from its datasheet in a file in `config/`. It sets the
  filter's noise and the limit of the stop detector.
- Start with the car parked for a few seconds, then drive. Output begins once five
  fixes in a row lie on a straight line at 3 m/s or more. With `initial_speed`
  (m/s) and `initial_heading` (degrees anticlockwise from east) it begins at once.
- The covariance in each GPS message decides how far that fix is trusted, limited to
  1 to 50 m. Many receivers are too optimistic in streets with tall buildings.

## What was checked

Stage 9.1 feeds the best set of Stage 8.8 one sample at a time, as in a car. A late
GPS fix is applied at the time it was measured, and the IMU samples since then are
run again.

- **It gives the same result as the offline filter.** With the same start and GPS
  0.2 s late, positions are identical on all six drives. What is known at the moment
  itself, before the late fix arrives, has a 95% error at most 0.7 m larger.
- **It can start without the reference.** It waits until five fixes in a row lie on
  a straight line at driving speed, which took 20 to 148 s. From there its errors
  are nearly those of the filter that was given the start.

It has only been run on recorded drives, not on a car.
