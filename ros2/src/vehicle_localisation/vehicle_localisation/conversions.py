"""Between ROS messages and the plain numbers of the filter."""

from math import cos, radians, sin

import numpy as np

from . import repository  # noqa: F401  (makes the import below work)
import stage09_1_live_filter as live  # noqa: F401  (adds common/ to the path)
import gnss

UNKNOWN_VARIANCE = 1e6  # For the directions a 2D filter knows nothing about


def seconds(stamp, epoch):
    """Seconds since `epoch` (whole seconds), so that no precision is lost."""
    return stamp.sec - epoch + stamp.nanosec * 1e-9


def set_stamp(stamp, time, epoch):
    nanoseconds = round(time * 1e9)
    stamp.sec = epoch + nanoseconds // 1_000_000_000
    stamp.nanosec = nanoseconds % 1_000_000_000


class LocalPlane:
    """Metres east and north on a plane touching the Earth at the origin."""

    def __init__(self, latitude, longitude, altitude):
        lat, lon = radians(latitude), radians(longitude)
        self.origin = gnss.earth_centred(lat, lon, altitude)
        self.rotation = gnss.enu_rotation(lat, lon)

    def to_plane(self, latitude, longitude, altitude):
        position = gnss.earth_centred(radians(latitude), radians(longitude), altitude)
        return self.rotation @ (position - self.origin)

    def to_earth(self, east_north_up):
        """Latitude and longitude in degrees, and height."""
        lat, lon, height = gnss.geodetic(
            self.origin + self.rotation.T @ np.asarray(east_north_up))
        return float(np.degrees(lat)), float(np.degrees(lon)), float(height)


def set_heading(quaternion, heading):
    quaternion.z, quaternion.w = float(sin(heading / 2)), float(cos(heading / 2))


def heading_of(quaternion):
    return float(2.0 * np.arctan2(quaternion.z, quaternion.w))
