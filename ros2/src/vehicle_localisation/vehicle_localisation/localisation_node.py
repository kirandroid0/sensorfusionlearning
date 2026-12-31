"""
The live filter as a ROS 2 node.

Subscribes
    imu/data (sensor_msgs/Imu): 100 Hz, axes forward, left and up (base_link),
        with gravity still in the acceleration.
    gps/fix (sensor_msgs/NavSatFix): about 1 Hz, stamped when measured and on the
        same clock as the IMU. Its covariance sets how far each fix is trusted.
Publishes
    odometry/filtered (nav_msgs/Odometry): position and heading in the map frame
        (x east, y north), speed and yaw rate in base_link, at the IMU's rate.
    diagnostics (diagnostic_msgs/DiagnosticArray): what became of each fix, and
        once a second how the IMU data is coming in.
    The transform map -> base_link, unless publish_tf is false.

Nothing is published until the car has driven straight for a few seconds, because
GPS alone cannot tell which way a parked car points. Set initial_speed and
initial_heading to start on the first fix instead.
"""

from math import isfinite, nan, radians

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos_overriding_options import QoSOverridingOptions
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from tf2_ros import TransformBroadcaster

from .conversions import (
    UNKNOWN_VARIANCE, LocalPlane, live, seconds, set_heading, set_stamp,
)
from .running import ros

# Best effort accepts any sender. The replay overrides it, to lose no message.
SENSOR_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=200,
                        reliability=ReliabilityPolicy.BEST_EFFORT)
GOOD = ("accept", "start", "waiting")
STATUS_STEPS = 100  # IMU samples per status message

# ROS orders both covariances x, y, z, roll, pitch, yaw.
UNKNOWN = np.diag([UNKNOWN_VARIANCE] * 6)
POSE_PART, STATE_PART = np.ix_((0, 1, 5), (0, 1, 5)), np.ix_((0, 1, 3), (0, 1, 3))


class LocalisationNode(Node):
    def __init__(self):
        super().__init__("localisation")

        def parameter(name, default):
            return self.declare_parameter(name, default).value

        noise, gyro_limit = live.gyro_settings(
            radians(parameter("gyro_noise_density", 0.0046)),            # deg/s/sqrt(Hz)
            radians(parameter("gyro_bias_stability", 1.6)) / 3600.0)     # deg/h
        speed = parameter("initial_speed", nan)                          # m/s
        heading = radians(parameter("initial_heading", nan))  # deg, anticlockwise from east
        known = isfinite(speed) and isfinite(heading)
        self.filter = live.LiveFilter(
            parameter("mode", "robust"), noise, gyro_limit,
            (speed, heading) if known else None)
        self.gyro_variance = noise.gyro**2

        # Where the map frame has its origin; by default the first fix.
        origin = [parameter(f"origin_{name}", nan)
                  for name in ("latitude", "longitude", "altitude")]
        self.plane = LocalPlane(*origin) if all(map(isfinite, origin)) else None
        self.map_frame = parameter("map_frame", "map")
        self.base_frame = parameter("base_frame", "base_link")
        self.tf = TransformBroadcaster(self) if parameter("publish_tf", True) else None
        self.epoch = None  # Whole seconds of the first IMU stamp
        self.warned = 0

        self.odometry = self.create_publisher(Odometry, "odometry/filtered", 50)
        self.diagnostics = self.create_publisher(DiagnosticArray, "diagnostics", 10)
        options = {"qos_overriding_options": QoSOverridingOptions.with_default_policies()}
        self.create_subscription(Imu, "imu/data", self.on_imu, SENSOR_QOS, **options)
        self.create_subscription(NavSatFix, "gps/fix", self.on_fix, SENSOR_QOS, **options)
        self.get_logger().info(
            f"{self.filter.mode} mode, waiting for IMU and GPS"
            + ("" if known else "; the car must drive straight before output starts"))

    # ---------- input ----------

    def on_imu(self, message):
        if self.epoch is None:
            self.epoch = message.header.stamp.sec
        a, w = message.linear_acceleration, message.angular_velocity
        values = (a.x, a.y, a.z, w.x, w.y, w.z)
        if not all(map(isfinite, values)):
            return
        before = self.filter.step
        resets = self.filter.resets
        reports = self.filter.add_imu(
            seconds(message.header.stamp, self.epoch), values[:3], values[3:])
        if self.filter.resets > resets:
            self.get_logger().warning("IMU was silent for over 1 s: starting again",
                                      throttle_duration_sec=10.0)
        self.report(reports)
        self.check_rate()
        if self.filter.step != before or self.filter.resets > resets:
            self.publish()
        if self.filter.step // STATUS_STEPS != before // STATUS_STEPS:
            self.diagnose(
                self.filter.time(), "IMU",
                "waiting for a start" if self.filter.filter is None else "running",
                {"samples filled in": self.filter.filled,
                 "samples left out": self.filter.dropped,
                 "restarts": self.filter.resets})

    def on_fix(self, message):
        position = message.latitude, message.longitude, message.altitude
        if (message.status.status < NavSatStatus.STATUS_FIX
                or not all(map(isfinite, position[:2]))):
            # Also the case if a driver never fills in the status.
            self.get_logger().warning(
                f"GPS message without a position (status {message.status.status})",
                throttle_duration_sec=10.0)
            return
        if self.epoch is None:
            return
        # A 2D fix has no height. The plane barely depends on it.
        position = (*position[:2], position[2] if isfinite(position[2]) else 0.0)
        if self.plane is None:
            self.plane = LocalPlane(*position)
        low, high = live.quality_stage.STD_RANGE
        std = live.ekf.GPS_STD
        if message.position_covariance_type != NavSatFix.COVARIANCE_TYPE_UNKNOWN:
            covariance = message.position_covariance
            std = float(np.sqrt((covariance[0] + covariance[4]) / 2.0))
        self.report(self.filter.add_fix(
            seconds(message.header.stamp, self.epoch),
            self.plane.to_plane(*position)[:2], float(np.clip(std, low, high))))

    def check_rate(self):
        """Warn once when the IMU clearly does not run at 100 Hz."""
        f = self.filter
        if not self.warned and f.step > 1000 and f.filled + f.dropped > 0.05 * f.step:
            self.warned = True
            self.get_logger().warning(
                f"The IMU does not deliver 100 even samples per second "
                f"({f.filled} filled in, {f.dropped} left out); expect a poorer result")

    # ---------- output ----------

    def publish(self):
        estimate = self.filter.estimate()
        if estimate is None:
            return
        x, y, speed, heading = estimate.state[:4].tolist()
        P = estimate.covariance

        message = Odometry()
        set_stamp(message.header.stamp, estimate.time, self.epoch)
        message.header.frame_id = self.map_frame
        message.child_frame_id = self.base_frame
        message.pose.pose.position.x, message.pose.pose.position.y = x, y
        set_heading(message.pose.pose.orientation, heading)
        pose = UNKNOWN.copy()
        pose[POSE_PART] = P[STATE_PART]
        message.pose.covariance = pose.ravel()  # Arrays pass faster than lists.
        message.twist.twist.linear.x = speed
        message.twist.twist.angular.z = estimate.yaw_rate
        twist = UNKNOWN.copy()
        twist[0, 0], twist[5, 5] = P[2, 2], self.gyro_variance + P[5, 5]
        message.twist.covariance = twist.ravel()
        self.odometry.publish(message)

        if self.tf is not None:
            transform = TransformStamped(header=message.header)
            transform.child_frame_id = self.base_frame
            transform.transform.translation.x = x
            transform.transform.translation.y = y
            transform.transform.rotation = message.pose.pose.orientation
            self.tf.sendTransform(transform)

    def report(self, reports):
        for report in reports:
            if report.action == "start":
                self.get_logger().info("Position found, output starts")
            elif report.action == "clock":
                self.get_logger().warning(
                    "GPS fix stamped over 10 s ahead of the IMU: do they share a clock?",
                    throttle_duration_sec=10.0)
            elif report.action == "late":
                self.get_logger().warning(
                    "GPS fix not used: over 1 s behind the IMU, or out of order. "
                    "Is the computer keeping up?", throttle_duration_sec=10.0)
            self.diagnose(report.time, "GPS fix", report.action,
                          {"nis": f"{report.nis:.2f}"}, report.action in GOOD)

    def diagnose(self, time, subject, text, values, good=True):
        message = DiagnosticArray(status=[DiagnosticStatus(
            name=f"localisation: {subject}", message=text,
            level=DiagnosticStatus.OK if good else DiagnosticStatus.WARN,
            values=[KeyValue(key=k, value=str(v)) for k, v in values.items()])])
        set_stamp(message.header.stamp, time, self.epoch)
        self.diagnostics.publish(message)


def main():
    with ros():
        rclpy.spin(LocalisationNode())
