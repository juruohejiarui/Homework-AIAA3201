"""Bidirectional Farneback flow in pixel units of each source canvas."""
import cv2


FARNEBACK_PARAMETERS = (0.5, 3, 15, 3, 5, 1.2, 0)


def farneback(previous, current):
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    forward = cv2.calcOpticalFlowFarneback(previous_gray, current_gray, None, *FARNEBACK_PARAMETERS)
    backward = cv2.calcOpticalFlowFarneback(current_gray, previous_gray, None, *FARNEBACK_PARAMETERS)
    return forward.transpose(2, 0, 1), backward.transpose(2, 0, 1)
