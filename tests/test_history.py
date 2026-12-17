from src.history_manager import HistoryManager
from src.statistics import Statistics
from src.parking_counter import Counts


def test_history_save_read_delete(tmp_path):
    path=tmp_path/'history.csv'; h=HistoryManager(path)
    assert h.read()==[]
    row=dict(session_id='a',date='2026-01-01',start_time='2026-01-01T12:00:00',video_name='test.mp4',frames_processed=2,avg_empty=1,avg_occupied=1,avg_moving_car=2,avg_occupancy=50,duration_seconds=1)
    h.save(row); h.save(row); h.save(dict(row,session_id='b'))
    assert len(HistoryManager(path).read())==2
    assert h.read()[0]['video_name']=='test.mp4'
    h.delete({'a'})
    assert [r['session_id'] for r in h.read()]==['b']
    h.delete({'b'}); assert h.read()==[]


def test_statistics_bounded_and_all_averages():
    stats=Statistics(window=2,max_points=2)
    stats.add(1,0,Counts(2,0,0)); stats.add(2,1,Counts(0,2,1)); stats.add(3,2,Counts(0,2,2))
    assert len(stats.points)==2 and stats.n==3
    assert stats.points[0]['smoothed']==50 and stats.points[1]['smoothed']==100
    assert stats.averages()['avg_occupancy']==66.6667
