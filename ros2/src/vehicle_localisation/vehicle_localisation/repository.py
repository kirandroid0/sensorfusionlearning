"""
Finds the repository, whose filter code the nodes use instead of a copy.

The workspace lies inside the repository (ros2/), so the installed nodes do too.
Set SENSOR_FUSION_ROOT if the workspace was built somewhere else.
"""

import os
from pathlib import Path
import sys

MARKER = Path("stages/stage09_ros2/stage09_1_live_filter.py")


def find_root():
    given = os.environ.get("SENSOR_FUSION_ROOT")
    places = [Path(given)] if given else Path(__file__).resolve().parents
    for place in places:
        if (place / MARKER).is_file():
            return place
    raise RuntimeError(
        "Cannot find the sensor fusion repository. Build the workspace inside it, "
        "or set SENSOR_FUSION_ROOT to its folder.")


sys.path[:0] = [str((find_root() / MARKER).parent)]
