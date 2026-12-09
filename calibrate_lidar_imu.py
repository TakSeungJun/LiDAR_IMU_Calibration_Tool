#!/usr/bin/env python3
"""Direct script entry point (also installable as `lidar-imu-calib` via pyproject.toml)."""

from li_calib.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
