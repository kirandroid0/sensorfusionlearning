from glob import glob

from setuptools import setup

NAME = "vehicle_localisation"

setup(
    name=NAME,
    version="0.1.0",
    packages=[NAME],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{NAME}"]),
        (f"share/{NAME}", ["package.xml"]),
        *((f"share/{NAME}/{folder}", glob(f"{folder}/*"))
          for folder in ("launch", "config", "rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="kirandroid0",
    maintainer_email="kirandroid0@users.noreply.github.com",
    description="Vehicle position, speed and heading from GPS and an IMU.",
    entry_points={"console_scripts": [
        f"localisation_node = {NAME}.localisation_node:main",
        f"replay_node = {NAME}.replay_node:main",
        f"compare_node = {NAME}.compare_node:main",
    ]},
)
