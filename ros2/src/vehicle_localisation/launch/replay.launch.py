"""
Plays a recorded drive through the localisation node, shows it in RViz, and prints
the error at the end.

    ros2 launch vehicle_localisation replay.launch.py drive:=tokyo/run2 rate:=5.0
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from vehicle_localisation.conversions import gnss, live

PACKAGE = "vehicle_localisation"
ARGUMENTS = {
    "drive": ("nagoya/run1", "nagoya/run1 to run3 or tokyo/run1 to run3"),
    "rate": ("1.0", "times real speed"),
    "duration": ("0.0", "seconds of the recording to play; 0 for all"),
    "gps_delay": ("0.2", "seconds by which each GPS fix arrives late"),
    "config": ("adis16505.yaml", "file in the config folder"),
    "rviz": ("true", "show the drive in RViz"),
    "save_to": ("''", "CSV file for the resulting odometry"),
}


def nodes(context):
    value = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    # Same map origin as the reference, so that the two can be compared.
    lat, lon, height = gnss.geodetic(live.drives.load_drive(value["drive"])[1]["origin"])
    origin = {"origin_latitude": live.np.degrees(lat).item(),
              "origin_longitude": live.np.degrees(lon).item(),
              "origin_altitude": float(height)}
    # A replay faster than real speed must not lose messages.
    reliable = {f"qos_overrides./{topic}.subscription.{key}": setting
                for topic in ("imu/data", "gps/fix")
                for key, setting in (("reliability", "reliable"), ("depth", 1000))}
    share = FindPackageShare(PACKAGE)
    compare = Node(package=PACKAGE, executable="compare_node", output="screen",
                   parameters=[{"save_to": value["save_to"].strip("'")}])
    return [
        Node(package=PACKAGE, executable="localisation_node", output="screen",
             parameters=[PathJoinSubstitution([share, "config", value["config"]]),
                         origin, reliable]),
        compare,
        Node(package="rviz2", executable="rviz2", output="log",
             arguments=["-d", PathJoinSubstitution([share, "rviz", "replay.rviz"])],
             parameters=[{"use_sim_time": True}],
             # RViz draws through X11, and crashes on Wayland (as in WSL) without this.
             additional_env={"QT_QPA_PLATFORM": "xcb"},
             condition=IfCondition(LaunchConfiguration("rviz"))),
        Node(package=PACKAGE, executable="replay_node", output="screen",
             parameters=[{"drive": value["drive"], "rate": float(value["rate"]),
                          "duration": float(value["duration"]),
                          "gps_delay": float(value["gps_delay"])}]),
        RegisterEventHandler(OnProcessExit(
            target_action=compare, on_exit=[EmitEvent(event=Shutdown())])),
    ]


def generate_launch_description():
    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value=default, description=text)
          for name, (default, text) in ARGUMENTS.items()),
        OpaqueFunction(function=nodes),
    ])
