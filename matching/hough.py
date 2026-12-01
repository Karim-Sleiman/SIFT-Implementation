'''
Hough transform clustering of matches by predicted object pose (section 7.3).
'''
import numpy as np

import config.config as config

TWO_PI = 2 * np.pi
LOCATION_DIMS = ("x", "y")


class Hough:
    def __init__(self, database):
        '''
        Votes are poses of the database's training images.
        '''
        self.database = database
        self.table = {}  # (object, orientation bin, scale bin, x bin, y bin) -> [match indices]
        self.matches = []
        self.poses = {}  # match index -> (object, dtheta, s, x_c, y_c)

    def predict_pose(self, match, query_arrays: dict) -> tuple:
        '''
        (object id, dtheta in [0, 2pi), s, x_c, y_c): the training image's centre as seen in the query image.
        '''
        db, q, m = self.database, match.query, match.nearest
        size = db.image_size.get(db.image[m])
        if size is None:
            raise ValueError(f"Training image {db.image[m]} has no stored size.")
        w, h = size
        s = query_arrays["sigma"][q] / db.sigma[m]
        dtheta = float(np.mod(query_arrays["theta"][q] - db.theta[m], TWO_PI))
        c, sn = np.cos(dtheta), np.sin(dtheta)
        dx, dy = (w - 1) / 2 - db.x[m], (h - 1) / 2 - db.y[m]  # centre minus the training keypoint
        x_c = query_arrays["x"][q] + s * (c * dx - sn * dy)
        y_c = query_arrays["y"][q] + s * (sn * dx + c * dy)
        return int(db.object[m]), dtheta, float(s), float(x_c), float(y_c)

    def _largest_dimension(self, match) -> float:
        return float(max(self.database.image_size[self.database.image[match.nearest]]))

    @staticmethod
    def bin_coordinates(pose: tuple, largest_dimension: float) -> dict:
        '''
        Continuous bin coordinates: orientation, scale, and x, y on the grid of each scale bin {b: (u_x, u_y)}.
        '''
        _, dtheta, s, x_c, y_c = pose
        u_o = np.degrees(dtheta) / config.HOUGH_ORIENTATION_BIN
        u_s = np.log(s) / np.log(config.HOUGH_SCALE_FACTOR)
        location = {}
        for b in Hough.two_closest(u_s):
            width = config.HOUGH_LOCATION_FRACTION * largest_dimension * config.HOUGH_SCALE_FACTOR ** (b + 0.5)
            location[b] = (x_c / width, y_c / width)
        return {"orientation": u_o, "scale": u_s, "location": location}

    @staticmethod
    def two_closest(u: float, wrap: int = None) -> tuple:
        '''
        The two bins whose centres (i + 0.5) are closest to u; wrap gives the number of bins on a circle.
        '''
        i = int(np.floor(u - 0.5))
        bins = (i, i + 1)
        return tuple(b % wrap for b in bins) if wrap else bins

    @staticmethod
    def orientation_bins() -> int:
        return int(round(360 / config.HOUGH_ORIENTATION_BIN))

    def keys(self, pose: tuple, largest_dimension: float) -> list:
        '''
        The 16 bins one vote goes to (2 orientations x 2 scales x 2 x x 2 y).
        '''
        u = self.bin_coordinates(pose, largest_dimension)
        out = []
        for o in self.two_closest(u["orientation"], self.orientation_bins()):
            for b, (u_x, u_y) in u["location"].items():
                for bx in self.two_closest(u_x):
                    for by in self.two_closest(u_y):
                        out.append((pose[0], o, b, bx, by))
        return out

    def vote(self, matches: list, query_arrays: dict) -> dict:
        '''
        Hash table key -> match indices, from the matches the ratio test accepted.
        '''
        self.table, self.matches, self.poses = {}, list(matches), {}
        for i, match in enumerate(self.matches):
            if not match.accepted:
                continue
            pose = self.predict_pose(match, query_arrays)
            self.poses[i] = pose
            for key in self.keys(pose, self._largest_dimension(match)):
                self.table.setdefault(key, []).append(i)
        return self.table

    def clusters(self, min_votes: int = None) -> list:
        '''
        [(key, match indices)] for bins with at least min_votes entries, largest first, ties by key.
        '''
        n = config.HOUGH_MIN_VOTES if min_votes is None else min_votes
        found = [(key, members) for key, members in self.table.items() if len(members) >= n]
        return sorted(found, key=lambda kv: (-len(kv[1]), kv[0]))

    def verify_hough(self):
        '''
        Raises if a vote is not in exactly 16 bins, the totals disagree, or a member lies over one bin from its key.
        '''
        per_match = {}
        for members in self.table.values():
            for i in members:
                per_match[i] = per_match.get(i, 0) + 1
        wrong = {i: c for i, c in per_match.items() if c != 16}
        if wrong or set(per_match) != set(self.poses):
            raise ValueError(f"Hough check failed: votes not in exactly 16 bins: {dict(list(wrong.items())[:5])}, "
                             f"missing {sorted(set(self.poses) - set(per_match))[:5]}.")
        entries = sum(len(m) for m in self.table.values())
        if entries != 16 * len(self.poses):
            raise ValueError(f"Hough check failed: {entries} entries for {len(self.poses)} votes (expected {16 * len(self.poses)}).")
        n_o = self.orientation_bins()
        for key, members in self.table.items():
            obj, o, b, bx, by = key
            for i in members:
                pose = self.poses[i]
                u = self.bin_coordinates(pose, self._largest_dimension(self.matches[i]))
                d_o = abs(np.mod(u["orientation"] - (o + 0.5) + n_o / 2, n_o) - n_o / 2)
                if b not in u["location"]:
                    raise ValueError(f"Hough check failed: match {i} in scale bin {b}, u_s = {u['scale']:.3f}.")
                u_x, u_y = u["location"][b]
                far = {"object": pose[0] != obj, "orientation": d_o > 1, "scale": abs(u["scale"] - (b + 0.5)) > 1,
                       "x": abs(u_x - (bx + 0.5)) > 1, "y": abs(u_y - (by + 0.5)) > 1}
                bad = [k for k, v in far.items() if v]
                if bad:
                    raise ValueError(f"Hough check failed: match {i} in bin {key} is off in {bad}.")
