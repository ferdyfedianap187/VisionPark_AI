from threading import Event
import cv2
import numpy as np
import pytest
from src.video_processor import inspect_video, Settings, VideoJob
from src.utils import DEFAULT_VIDEO
from src.parking_counter import Counts
from src.history_manager import HistoryManager


@pytest.fixture
def small_video(tmp_path):
    path = tmp_path/'sample.mp4'
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,64))
    assert writer.isOpened(), 'Codec MP4 test tidak tersedia'
    try:
        for i in range(12): writer.write(np.full((64,64,3),i,dtype=np.uint8))
    finally: writer.release()
    return path


def test_original_video():
    info=inspect_video(DEFAULT_VIDEO)
    assert (info.width,info.height)==(1920,1080)
    assert info.frames>0 and info.fps>0 and info.duration>0


def test_invalid_video(tmp_path):
    with pytest.raises(FileNotFoundError): inspect_video(tmp_path/'missing.mp4')
    p=tmp_path/'empty.mp4'; p.touch()
    with pytest.raises(ValueError): inspect_video(p)
    p.write_bytes(b'not a video')
    with pytest.raises(ValueError): inspect_video(p)


class FakeDetector:
    def predict(self,frame,conf,imgsz):
        return frame,Counts(2,1,3)


def test_completion_interval_and_replay(small_video,tmp_path):
    info=inspect_video(small_video)
    h=HistoryManager(tmp_path/'history.csv')
    for _ in range(2):
        job=VideoJob(small_video,'sample.mp4',info,Settings(interval=3),FakeDetector,history=h).start()
        job.thread.join(10)
        snap=job.snapshot()
        assert snap['status']=='completed',snap['error']
        assert snap['processed']==4 and snap['frame']==12 and snap['jpeg']
        assert [p['frame'] for p in snap['points']]==[1,4,7,10]
    assert len(h.read())==2
    assert float(h.read()[0]['avg_occupancy'])==pytest.approx(33.3333)


def test_stop_and_temp_cleanup(small_video,tmp_path):
    info=inspect_video(small_video)
    entered, release=Event(),Event()
    class SlowDetector:
        def predict(self,frame,conf,imgsz):
            entered.set(); release.wait(5)
            return frame,Counts(1,0,0)
    h=HistoryManager(tmp_path/'history.csv')
    job=VideoJob(small_video,'sample.mp4',info,Settings(interval=1),SlowDetector,temporary=True,history=h).start()
    try:
        assert entered.wait(5)
        job.stop()
        assert job.snapshot()['status']=='stopping'
    finally:
        release.set(); job.thread.join(10)
    assert job.snapshot()['status']=='stopped'
    assert not small_video.exists() and not h.read()


def test_error_cleanup(small_video,tmp_path):
    info=inspect_video(small_video)
    def fail(): raise RuntimeError('model gagal')
    h=HistoryManager(tmp_path/'history.csv')
    job=VideoJob(small_video,'sample.mp4',info,Settings(),fail,temporary=True,history=h).start()
    job.thread.join(10)
    assert job.snapshot()['status']=='error'
    assert 'model gagal' in job.snapshot()['error']
    assert not small_video.exists() and not h.read()
