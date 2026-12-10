import cv2

class Filter:
    @staticmethod
    def inverse_colors(frame):
        return cv2.bitwise_not(frame)

    @staticmethod
    def binary_threshold(frame, threshold):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

