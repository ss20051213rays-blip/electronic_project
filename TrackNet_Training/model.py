"""
TrackNet model definition for TrackNet_Training.
Re-exports canonical BallTrackerNet from EE318_Tennis_Trajectory/tracknet_pytorch/model.py
to avoid duplicate model definitions across the repository.
"""

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from EE318_Tennis_Trajectory.tracknet_pytorch.model import BallTrackerNet, ConvBlock  # noqa: E402,F401

__all__ = ["BallTrackerNet", "ConvBlock"]
