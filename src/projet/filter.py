import cv2

class Filter:
    @staticmethod
    def inverse_colors(frame):
        return cv2.bitwise_not(frame)
