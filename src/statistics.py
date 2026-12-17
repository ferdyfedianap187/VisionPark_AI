from collections import deque
from src.parking_counter import Smoother


class Statistics:
    def __init__(self, window=5, max_points=600):
        self.n = 0
        self.sums = dict(empty=0, occupied=0, moving_car=0, occupancy=0.0)
        self.points = deque(maxlen=max_points)
        self.smoother = Smoother(window)

    def add(self, frame_number, seconds, counts):
        row = dict(frame=frame_number, seconds=seconds, empty=counts.empty,
                   occupied=counts.occupied, moving_car=counts.moving_car,
                   occupancy=counts.occupancy, smoothed=self.smoother.add(counts.occupancy))
        self.points.append(row)
        self.n += 1
        for key in self.sums:
            self.sums[key] += row[key]

    def averages(self):
        return {f'avg_{k}': round(v/self.n, 4) if self.n else 0.0 for k,v in self.sums.items()}
