"""Read RealSense .db3 recordings and build their HTML page.

    data_parser.py   RealSenseBag: frames, intrinsics and metadata from a recording
    visualize.py     the recording's HTML page
    wrench.py        force/torque measurements (WrenchStamped messages) from a .db3 file
"""

from .data_parser import Frame, RealSenseBag

__all__ = ["Frame", "RealSenseBag"]
