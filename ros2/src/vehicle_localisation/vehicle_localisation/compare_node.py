"""
Compares odometry/filtered with reference/odometry and prints the error.

It reports once no message has come for a few seconds. With save_to set, the
odometry is also written to that CSV file (seconds since the first reference).
"""

import time as wall

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.task import Future

from .conversions import heading_of, seconds
from .running import ros

QUIET = 5.0  # s without messages that end the comparison


class CompareNode(Node):
    def __init__(self):
        super().__init__("compare")
        self.save_to = self.declare_parameter("save_to", "").value
        self.epoch = None
        self.latest = None
        self.rows = {"estimate": [], "reference": []}
        self.done = Future()
        self.create_timer(0.5, self.check_finished)
        for name, topic in (("estimate", "odometry/filtered"),
                            ("reference", "reference/odometry")):
            self.create_subscription(
                Odometry, topic, lambda m, n=name: self.on_message(n, m), 1000)

    def on_message(self, name, message):
        if self.epoch is None:
            self.epoch = message.header.stamp.sec
        self.latest = wall.monotonic()
        position = message.pose.pose.position
        self.rows[name].append((
            seconds(message.header.stamp, self.epoch), position.x, position.y,
            message.twist.twist.linear.x, heading_of(message.pose.pose.orientation)))

    def check_finished(self):
        if (self.latest is not None and wall.monotonic() - self.latest > QUIET
                and not self.done.done()):
            self.done.set_result(True)

    def report(self):
        if not all(self.rows.values()):
            self.get_logger().warning("Nothing to compare: a topic stayed silent")
            return
        estimate, reference = (np.array(self.rows[n]) for n in self.rows)
        if self.save_to:
            np.savetxt(self.save_to, estimate, delimiter=",", fmt="%.6f", comments="",
                       header="time_s,x_m,y_m,speed_m_s,heading_rad")
        # Both sit on the 100 Hz grid, so matching stamps are equal but for rounding.
        i = np.searchsorted(estimate[:, 0], reference[:, 0] - 0.004)
        inside = i < len(estimate)
        i, reference = i[inside], reference[inside]
        match = np.abs(estimate[i, 0] - reference[:, 0]) < 0.004
        if not match.any():
            self.get_logger().warning("Nothing to compare: no stamps match")
            return
        error = np.hypot(*(estimate[i] - reference)[match, 1:3].T)
        self.get_logger().info(
            f"Position error at {len(error)} points: median {np.median(error):.2f} m, "
            f"95% {np.percentile(error, 95):.1f} m, largest {error.max():.1f} m")


def main():
    with ros():
        node = CompareNode()
        try:
            rclpy.spin_until_future_complete(node, node.done)
        finally:  # Also after Ctrl+C.
            node.report()
