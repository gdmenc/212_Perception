import cv2
import pyrealsense2 as rs


# D435i
class RealSenseCamera():
    def __init__(self, ):
        self.pipe = rs.pipeline()
        self.config = rs.config()

    def
        self.cam
        self.rgb_stream
        self.


    def enable_stream(self):
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    def get_camera_information(self, ):


    def live_feed(self):
        self.profile = self.pipe.start()
        while True:
            frameset = self.pipeline.wait_for_frames(timeout_ms=1000)
            if frameset.size() < 2:
                continue

            aligned_frameset = self.align.process(frameset)
            color_frame = aligned_frameset.get_color_frame()
            depth_frame = aligned_frameset.get_depth_frame()

            if not color_frame or not depth_frame:
                continue
            
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break