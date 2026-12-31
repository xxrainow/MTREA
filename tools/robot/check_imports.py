"""Import the LeRobot modules the robot PC uses, without opening any hardware."""

import sys
from importlib.metadata import version

from lerobot.async_inference.configs import RobotClientConfig  # noqa: F401
from lerobot.datasets.aggregate import aggregate_datasets  # noqa: F401
from lerobot.motors.feetech import OperatingMode  # noqa: F401
from lerobot.robots.so_follower import SO101Follower  # noqa: F401
from lerobot.scripts import lerobot_record  # noqa: F401
from lerobot.teleoperators.so_leader import SO101Leader  # noqa: F401

print(f"Python {sys.version.split()[0]}, lerobot {version('lerobot')}, torch {version('torch')}: imports ok")
