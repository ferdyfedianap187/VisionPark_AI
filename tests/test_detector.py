import numpy as np
import pytest
from src.detector import Detector
from src.parking_counter import Counts, count_classes, validate_names, EXPECTED_NAMES, parking_status
from src.utils import MODEL_PATH, DEFAULT_VIDEO


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError): Detector(tmp_path/'missing.pt')


def test_mapping():
    assert validate_names(['empty','moving_car','occupied']) == EXPECTED_NAMES
    with pytest.raises(ValueError,match='Metadata kelas'):
        validate_names({0:'occupied',1:'moving_car',2:'empty'})
    with pytest.raises(ValueError): count_classes([3],EXPECTED_NAMES)


def test_counts_and_occupancy():
    c = count_classes([0,0,1,1,1,2],EXPECTED_NAMES)
    assert c == Counts(empty=2,occupied=1,moving_car=3)
    assert c.total == 3
    assert c.occupancy == pytest.approx(100/3)
    assert c.availability == pytest.approx(200/3)
    assert Counts(moving_car=5).occupancy == Counts().availability == 0
    assert parking_status(30)[0].endswith('lengang')
    assert parking_status(30.5)[0].endswith('ramai')
    assert parking_status(70.5)[0].endswith('penuh')


@pytest.fixture(scope='module')
def real_detector():
    pytest.importorskip('ultralytics',reason='Instal requirements untuk uji model asli')
    return Detector(MODEL_PATH)


def test_real_model_load(real_detector):
    assert real_detector.names == EXPECTED_NAMES


def test_real_prediction(real_detector):
    import cv2
    cap = cv2.VideoCapture(str(DEFAULT_VIDEO))
    try:
        ok,frame = cap.read()
        assert ok
        annotated,counts = real_detector.predict(frame,0.45,640)
        assert annotated.shape == frame.shape
        assert isinstance(counts,Counts)
        assert all(isinstance(x,int) and x>=0 for x in (counts.empty,counts.occupied,counts.moving_car))
    finally:
        cap.release()
