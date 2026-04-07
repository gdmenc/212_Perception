import cv2

class WebCam():
    def __init__(self):
        self.cap = cv2.VideoCapture(0)

    def live_feed(self):
        if not self.cap.isOpened():
            exit()
        
        while True:
            ret, frame = self.cap.read()

            if not ret:
                break

            cv2.imshow("Live Feed", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()