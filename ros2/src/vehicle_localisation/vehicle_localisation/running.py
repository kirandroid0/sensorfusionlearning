"""Starting and stopping, the same for every node."""

from contextlib import contextmanager

import rclpy
from rclpy.executors import ExternalShutdownException


@contextmanager
def ros():
    """ROS 2 for the length of a `with` block, which Ctrl+C ends quietly."""
    rclpy.init()
    try:
        yield
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Ctrl+C can also hit in the middle of publishing, which then fails.
        if rclpy.ok():
            raise
    finally:
        try:
            rclpy.try_shutdown()
        except KeyboardInterrupt:  # It can come twice, once from ros2 launch.
            pass
