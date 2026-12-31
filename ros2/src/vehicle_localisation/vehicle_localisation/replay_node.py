"""
Plays one of the recorded drives of Stage 8 as if the car were driving now.

Publishes imu/data and gps/fix for the localisation node, reference/odometry (the
true path, for comparison only) and /clock. The GPS positions are those computed
in Stage 8.2; each fix is sent late, as by a real receiver, and carries the error
size that Stage 8.5 gives it.

The localisation node reports every second how far it has come. If it falls behind,
the replay waits for it, whatever `rate` says.
"""

import time as wall

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus

from .conversions import LocalPlane, gnss, live, seconds, set_heading, set_stamp
from .running import ros

# The GPS time scale starts in 1980, and is 18 s ahead of UTC since 2017.
GPS_TO_UNIX = 315_964_800 - 18
CLOCK_STEPS = 10  # IMU samples per /clock message
MAX_LAG = 3.0       # s of the recording the node may be behind
PATIENCE = 5.0      # s to wait for a report before going on without


def main():
    with ros():
        play()


def play():
    node = Node("replay")

    def parameter(name, default):
        return node.declare_parameter(name, default).value

    drive = parameter("drive", "nagoya/run1")
    rate = parameter("rate", 1.0)              # Times real speed
    gps_delay = parameter("gps_delay", 0.2)    # s
    duration = parameter("duration", 0.0)      # s of the recording; 0 for all of it

    imu, ref = live.drives.load_drive(drive)
    fixes = live.gps_stage.load_fixes(drive)
    sizes = live.quality_stage.predicted_std(fixes, live.frozen_stage.GPS_ERROR_MODEL)
    lat, lon, height = gnss.geodetic(ref["origin"])
    plane = LocalPlane(float(np.degrees(lat)), float(np.degrees(lon)), height)
    epoch = round(ref["start"]) + GPS_TO_UNIX

    imu_out = node.create_publisher(Imu, "imu/data", 1000)
    fix_out = node.create_publisher(NavSatFix, "gps/fix", 50)
    true_out = node.create_publisher(Odometry, "reference/odometry", 50)
    clock_out = node.create_publisher(Clock, "/clock", 10)

    processed = []  # Latest time the node has reported, once it has

    def on_diagnostics(message):
        if message.status[0].name == "localisation: IMU":
            processed[:] = [seconds(message.header.stamp, epoch)]

    node.create_subscription(DiagnosticArray, "diagnostics", on_diagnostics, 50)

    def wait_for_filter(time):
        """Returns False if the reports stopped coming."""
        deadline = wall.monotonic() + PATIENCE
        rclpy.spin_once(node, timeout_sec=0.0)
        # Without any report so far, another node may be listening.
        while processed and time - processed[0] > MAX_LAG:
            if wall.monotonic() > deadline:
                node.get_logger().warning("No more reports from the filter")
                return False
            rclpy.spin_once(node, timeout_sec=0.1)
        return True

    def send_imu(time, accel, gyro):
        message = Imu()
        set_stamp(message.header.stamp, time, epoch)
        message.header.frame_id = "base_link"
        message.orientation_covariance[0] = -1.0  # No orientation in here.
        a, w = message.linear_acceleration, message.angular_velocity
        a.x, a.y, a.z = accel
        w.x, w.y, w.z = gyro
        imu_out.publish(message)

    def send_fix(i):
        message = NavSatFix()
        set_stamp(message.header.stamp, float(fixes["time_s"][i]), epoch)
        message.header.frame_id = "base_link"
        message.status.status = NavSatStatus.STATUS_FIX
        message.latitude, message.longitude, message.altitude = plane.to_earth(
            (fixes["x_m"][i], fixes["y_m"][i], fixes["up_m"][i]))
        variance = float(sizes[i]) ** 2
        # The filter is 2D, so the height gets the same rough size.
        message.position_covariance = [variance, 0.0, 0.0, 0.0, variance, 0.0,
                                       0.0, 0.0, variance]
        message.position_covariance_type = NavSatFix.COVARIANCE_TYPE_APPROXIMATED
        fix_out.publish(message)

    def send_reference(i):
        message = Odometry()
        set_stamp(message.header.stamp, float(ref["time"][i]), epoch)
        message.header.frame_id, message.child_frame_id = "map", "reference"
        message.pose.pose.position.x = float(ref["x"][i])
        message.pose.pose.position.y = float(ref["y"][i])
        set_heading(message.pose.pose.orientation, ref["heading"][i])
        message.twist.twist.linear.x = float(np.hypot(ref["vx"][i], ref["vy"][i]))
        true_out.publish(message)

    times = imu["time"].tolist()
    if duration > 0:
        times = times[:round(duration / live.DT)]
    accel, gyro = imu["accel"].tolist(), imu["gyro"].tolist()
    while rclpy.ok() and not imu_out.get_subscription_count():
        node.get_logger().info("Waiting for the localisation node", once=True)
        wall.sleep(0.1)
    wall.sleep(1.0)  # Time for the other connections.
    node.get_logger().info(f"Playing {drive} at {rate:g} times real speed")
    begin, fix, true, waiting = wall.monotonic(), 0, 0, True
    for k, time in enumerate(times):
        if not rclpy.ok():
            break
        wait = begin + (time - times[0]) / rate - wall.monotonic()
        if wait > 0.001:
            wall.sleep(wait)
        if k % CLOCK_STEPS == 0:
            clock = Clock()
            set_stamp(clock.clock, time, epoch)
            clock_out.publish(clock)
            waiting = waiting and wait_for_filter(time)
        send_imu(time, accel[k], gyro[k])
        while true < len(ref["time"]) and ref["time"][true] <= time + 1e-6:
            send_reference(true)
            true += 1
        while (fix < len(sizes)
               and fixes["time_s"][fix] + gps_delay <= time + 1e-6):
            send_fix(fix)
            fix += 1
    node.get_logger().info("Drive finished")
    for publisher in (imu_out, fix_out, true_out):
        publisher.wait_for_all_acked(rclpy.duration.Duration(seconds=10.0))
