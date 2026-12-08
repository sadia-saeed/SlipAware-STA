"""Read-only Gazebo truth alignment for RViz; no controller feedback outputs."""
from bisect import bisect_left
from collections import deque
import math

from .simulation_model import rotate_vector


class TruthDisplayFrame:
    """Freeze world->odom at encoder zero, never realign after a physical slide."""
    def __init__(self):
        self.samples = deque(maxlen=2000)
        self.origin = None

    def append(self, stamp, x, y, theta):
        self.samples.append((stamp, x, y, theta))

    def align_origin(self, stamp):
        if self.origin is not None:
            return True
        rows = list(self.samples)
        if not rows or not rows[0][0] <= stamp <= rows[-1][0]:
            return False
        index = bisect_left([row[0] for row in rows], stamp)
        if rows[index][0] == stamp:
            self.origin = rows[index][1:]
        else:
            a, b = rows[index-1], rows[index]
            fraction = (stamp-a[0])/(b[0]-a[0])
            delta = math.atan2(math.sin(b[3]-a[3]), math.cos(b[3]-a[3]))
            self.origin = (a[1]+fraction*(b[1]-a[1]), a[2]+fraction*(b[2]-a[2]), a[3]+fraction*delta)
        return True

    def vector(self, vector):
        theta = self.origin[2]
        return rotate_vector(vector, (0., 0., -math.sin(theta/2), math.cos(theta/2)))

    def pose(self, position, quaternion):
        x, y, theta = self.origin
        xyz = self.vector((position[0]-x, position[1]-y, position[2]))
        qx, qy, qz, qw = quaternion
        s, c = -math.sin(theta/2), math.cos(theta/2)
        return xyz, (c*qx-s*qy, c*qy+s*qx, c*qz+s*qw, c*qw-s*qz)
