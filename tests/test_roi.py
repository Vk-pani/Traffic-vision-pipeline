import numpy as np
from src.vehicle_roi import extract_roi


def test_valid_bbox():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    roi = extract_roi(frame, [10, 20, 60, 80])

    assert roi is not None
    assert roi.shape == (60, 50, 3)


def test_negative_coordinates():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    roi = extract_roi(frame, [-10, -20, 60, 80])

    assert roi is not None
    assert roi.shape == (80, 60, 3)


def test_out_of_bounds():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    roi = extract_roi(frame, [150, 50, 250, 150])

    assert roi is not None
    assert roi.shape == (50, 50, 3)


def test_completely_outside_frame():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    roi = extract_roi(frame, [250, 150, 300, 200])

    assert roi is None


def test_zero_area():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    roi = extract_roi(frame, [20, 20, 20, 50])

    assert roi is None


def test_inverted_bbox():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    roi = extract_roi(frame, [60, 80, 10, 20])

    assert roi is None


def test_none_frame():
    roi = extract_roi(None, [10, 20, 60, 80])

    assert roi is None


def test_empty_frame():
    frame = np.empty((0, 0, 3), dtype=np.uint8)
    roi = extract_roi(frame, [10, 20, 60, 80])

    assert roi is None


def test_float_coordinates():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    roi = extract_roi(frame, [10.5, 20.8, 60.9, 80.2])

    assert roi is not None
    assert roi.shape == (60, 50, 3)


def test_crop_content():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[20:80, 10:60] = [100, 150, 200]

    roi = extract_roi(frame, [10, 20, 60, 80])
    expected_roi = np.full((60, 50, 3),
                           [100, 150, 200],
                           dtype=np.uint8)

    assert np.array_equal(roi, expected_roi)


def test_full_frame():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    roi = extract_roi(frame, [0, 0, 200, 100])

    assert np.array_equal(roi, frame)