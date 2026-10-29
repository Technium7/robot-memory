import numpy as np

from robot_memory.compare_videos import stitch_panels


def test_stitch_panels_places_frames_left_to_right():
    left = np.zeros((4, 5, 3), dtype=np.uint8)
    right = np.full((4, 5, 3), 255, dtype=np.uint8)
    image = stitch_panels([left, right], ["A", "B"], [False, True])
    assert image.shape[0] == 4 + 44
    assert image.shape[1] == 10
    assert image[-1, 0, 0] == 0
    assert image[-1, -1, 0] == 255
