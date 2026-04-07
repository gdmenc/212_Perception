import faulthandler
faulthandler.enable()

import sys
print("python:", sys.executable)

import pyrealsense2 as rs
print("pyrealsense2 imported from:", rs.__file__)

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

print("before start")
profile = pipe.start(cfg)
print("after start")

try:
    for i in range(10):
        frames = pipe.wait_for_frames()
        depth = frames.get_depth_frame()
        print("frame", i, bool(depth))
finally:
    pipe.stop()