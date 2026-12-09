"""Online correlative lidar SLAM with a wheel-odometry motion prior."""
from itertools import product
import math

import numpy as np

from factory_bot.controllers import wrap
from factory_bot.ogm import OccupancyGridMapper


# Matching and integration constants are mirrored in factory_mapping_c/src/slam.c.
OFFSETS = np.asarray(list(product((-1, 0, 1), repeat=3)), dtype=float)
OFFSETS[:, 2] *= .375


class CorrelativeSlam:
    """Predict from odometry, correct against the accumulated map, integrate keyframes."""

    def __init__(self, width, height, resolution, origin):
        self.grid = OccupancyGridMapper(width, height, resolution, origin, max_range=12.)
        self.previous = None
        self.pose = None
        self.keyframe = None
        self.integrated = 0

    def update(self, prior, scan):
        if self.integrated:
            dx = prior[0] - self.previous[0]
            dy = prior[1] - self.previous[1]
            angle = self.pose[2] - self.previous[2]
            c, s = math.cos(angle), math.sin(angle)
            self.pose = (self.pose[0] + c * dx - s * dy, self.pose[1] + s * dx + c * dy,
                         wrap(self.pose[2] + prior[2] - self.previous[2]))
        else:
            self.pose = tuple(prior)
        self.previous = tuple(prior)
        ranges, angle, inc, minimum, maximum = scan
        stride = max(1, (len(ranges) + 95) // 96)
        beams = np.arange(0, len(ranges), stride)
        distances = np.asarray(ranges, dtype=float)[beams]
        valid = (distances > minimum) & (distances < min(maximum, 12.))
        angles = angle + beams[valid] * inc
        points = (.10 + distances[valid] * np.cos(angles), distances[valid] * np.sin(angles))

        moved = self.integrated < 3 or (
            math.dist(self.pose[:2], self.keyframe[:2]) >= .14 or
            abs(wrap(self.pose[2] - self.keyframe[2])) >= .10)
        integrated = len(angles) >= 12 and moved
        if integrated:
            if self.integrated >= 3:
                self.pose = self.match(points, self.pose)
            self.grid.update(*self.pose, *scan)
            self.keyframe = self.pose
            self.integrated += 1
        return self.pose, integrated

    def match(self, points, prior):
        odds = np.clip(self.grid.logodds.astype(float) * .5, -.15, 1.)
        height, width = odds.shape
        px, py = points

        def scores(candidates):
            yaw = candidates[:, 2:3]
            c, s = np.cos(yaw), np.sin(yaw)
            x = (candidates[:, :1] + c * px - s * py - self.grid.origin[0]) / self.grid.res - .5
            y = (candidates[:, 1:2] + s * px + c * py - self.grid.origin[1]) / self.grid.res - .5
            inside = (x >= 0) & (x < width-1) & (y >= 0) & (y < height-1)
            col = np.clip(np.floor(x).astype(int), 0, width-2)
            row = np.clip(np.floor(y).astype(int), 0, height-2)
            fx, fy = np.where(inside, x-col, 0.), np.where(inside, y-row, 0.)
            evidence = (1-fy)*((1-fx)*odds[row,col] + fx*odds[row,col+1]) + (
                fy*((1-fx)*odds[row+1,col] + fx*odds[row+1,col+1]))
            dx, dy, da = (candidates - prior).T
            da = np.arctan2(np.sin(da), np.cos(da))
            return np.where(inside, evidence, 0.).mean(axis=1) - .25*(dx*dx + dy*dy) - 1.5*da*da

        pose = np.asarray(prior)
        best = scores(pose[None, :])[0]
        for step in (.16, .08, .04, .02):
            candidates = pose + step * OFFSETS
            candidates[:, 2] = np.arctan2(np.sin(candidates[:, 2]), np.cos(candidates[:, 2]))
            for candidate, score in zip(candidates, scores(candidates)):
                if score > best + 1e-8:
                    pose, best = candidate, score
        return tuple(float(value) for value in pose)

    def to_occupancy(self):
        return self.grid.to_occupancy()
