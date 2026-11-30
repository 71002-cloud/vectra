"""Provide a sanity check so a person can review the result and decide whether
recalibration is needed.
"""

import cv2
import numpy as np
from pathlib import Path

from detection_display_class import FrameCapture, Display

camera_index = [1, 2]
camera_amount = len(camera_index)
queue_size_2 = 2
calibration_data = str(Path(__file__).parent / "stereo_calibration.npz")
data = np.load(calibration_data)
F = data["F"]

class CalibrationDebugDisplay(Display):
    def __init__(self, last_frame_owner, camera_amount, camera_index, f, people_manager=None, win_name="Sanity"):
        super().__init__(last_frame_owner, camera_amount, people_manager, win_name)

        self.camera_index = camera_index
        self.F = f
        self.l_mouse_x = 0
        self.l_mouse_y = 0
        self.r_mouse_x = 0
        self.r_mouse_y = 0

    def get_epipolar_line(self, x, y, side):  # 0 == left, 1 == right
        point = np.array([x, y, 1.0])

        if side == 0:
            line = self.F @ point
        else:
            line = self.F.T @ point

        return line  # Gives the values a, b, c used in distance

    @staticmethod
    def distance(a, b, c, x2, y2):
        return abs(a*x2 + b*y2 + c) / np.sqrt(a*a + b*b)

    def draw(self, frame, camera_index):
        if camera_index == self.camera_index[0]:
            cv2.circle(frame, (self.l_mouse_x, self.l_mouse_y), 4, (0, 255, 0), 2)
        else:
            a, b, c = self.get_epipolar_line(self.l_mouse_x, self.l_mouse_y, 0)
            height, width = frame.shape[:2]

            x1 = 0
            x2 = width - 1
            y1 = int((-a * x1 - c) / b)
            y2 = int((-a * x2 - c) / b)

            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (self.r_mouse_x, self.r_mouse_y), 4, (0, 0, 255), 2)
            distance = self.distance(a, b, c, self.r_mouse_x, self.r_mouse_y)
            cv2.putText(frame, f"distance: {distance:.3f}", (self.r_mouse_x + 10, self.r_mouse_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    def mouse_event_handler(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.l_mouse_x = min(x, 640) * 2  # (1280 / 640)
            self.l_mouse_y = y * 2  # (720 / 360)
        if event == cv2.EVENT_RBUTTONDOWN:
            self.r_mouse_x = max(x, 641) * 2 - 1280
            self.r_mouse_y = y * 2

    def custom(self, frame, camera_index):
        cv2.setMouseCallback(self.win_name, self.mouse_event_handler)
        self.draw(frame, camera_index)

class CalibrationSanityApp:
    def __init__(self, capture, display):
        self.capture = capture
        self.display = display

    def start(self):
        self.capture.start()
        self.display.start()

    def stop(self):
        self.capture.stop()
        self.display.stop()
        cv2.destroyAllWindows()

def main():
    capture = FrameCapture(camera_index=camera_index, camera_amount=camera_amount, queue_size=queue_size_2)
    display = CalibrationDebugDisplay(last_frame_owner=capture, camera_amount=camera_amount, camera_index=camera_index, f=F)
    app = CalibrationSanityApp(capture=capture, display=display)

    try:
        app.start()
        while display.running:
            display.display_loop()

    finally:
        app.stop()


if __name__ == "__main__":
    main()
