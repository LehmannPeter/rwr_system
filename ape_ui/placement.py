"""Placement guide: where to put the cube before a demonstration, and where the cubes have been so far.

No ROS here. server.py hands in workspace-camera frames (observe) a few times per second and tells this module when a
recording starts, stops, is saved or discarded. The page draws everything from info(): nothing is painted into the
camera image, so the recorded images cannot contain the overlay.

Arena coordinates, in cm, as the workspace camera sees the arena:
    x: 0 at the white surface's edge -> floor width at the red surface's edge
    y: 0 at the blue surface's edge  -> floor height at the yellow surface's edge
A cube lying on a surface has a coordinate outside the floor (e.g. x < 0 on the white surface). The floor size is an
estimate from the robot data of s02-s18 (26 x 33 cm); set "arena_floor_cm": [width, height] in station.json after
measuring it.

Modes:
    off         nothing is shown, nothing is logged (the default).
    single      Single P&P: one cube placed by hand per demo. The operator chooses the cube colour and where:
                  foot     at the foot of a surface: targets along that surface's edge, about CELL_CM apart
                  surface  lying low on a surface: targets along that edge, just outside the floor
                  wood     on the wooden floor: the least covered cell for that colour (surface is not used)
                The target moves on when a demo is saved.
    recovery    as single, plus the failed hand pose to start the demo in.
    continuous  no targets. While a recording runs, every place where the cube comes to rest is logged, so the
                coverage map grows with the run.

What is stored: one line per placement in <data>/placements.csv, and the placement of a demo in its .meta.json
("placement"). The coverage map counts those lines plus the positions measured from the earlier sessions
(placement_history.json, made on the Training machine).
"""
import csv
import json
import threading
import time
from pathlib import Path

try:
    from target import update_settings
except ImportError:   # imported as a package member
    from .target import update_settings

COLOURS = ("red", "blue", "yellow")
SIDES = ("red", "blue", "yellow", "white")
MODES = ("off", "single", "recovery", "continuous")
WHERE = ("foot", "surface", "wood")
POSES = ("thumb", "finger", "tips")     # recovery: cube under the thumb, under the 4 fingers, at the fingertips
POSE_TEXT = {"thumb": "cube under the thumb (thumb resting on the cube)",
             "finger": "cube under the 4 fingers (fingers resting on or beside the cube)",
             "tips": "hand stopped short, cube only at the fingertips"}
ORIENTATIONS = ("c0", "c1", "c2")
SETTING = "placement"
FLOOR_CM = (26.0, 33.0)
CELL_CM = 4.0
CUBE_CM = 5.5
# A cube lying low on a surface: where the camera reports its centre, in cm outside the floor's edge (negative =
# still inside). The floor's image-to-cm map does not hold on the inclined surfaces, so these differ per side; from
# the labelled s08 and s15 demos (cells L, W, R, Y), 1 to 3 demos per side.
ON_SURFACE_CM = {"blue": 4.5, "white": 0.7, "red": 1.5, "yellow": -1.4}
FOOT_GAP_CM = 0.5         # a cube at the foot: this far between cube and surface edge
ON_TARGET_CM = 1.5        # placement counts as on target within this distance
SIZE = (480, 270)         # frames are analysed at this size
LOG_COLUMNS = ["time", "session", "demo", "mode", "colour", "where", "surface", "pose", "target", "of", "round",
               "target_x", "target_y", "orientation", "x", "y", "source", "off_cm"]

# HSV ranges (OpenCV, hue 0-180). The blue cube is teal and darker than the blue surface, hence its wider range
# (rwr_il scripts/cube_track.py, 2026-11-30).
COL = {"red": {"hue": [(0, 8), (172, 180)], "s": 150, "v": 70}, "blue": {"hue": [(95, 128)], "s": 120, "v": 50},
       "yellow": {"hue": [(21, 32)], "s": 200, "v": 130},
       "wood": {"hue": [(13, 22)], "s": 110, "v": 60, "vmax": 215, "smax": 199}}
CUBE_COL = {**COL, "blue": {"hue": [(88, 128)], "s": 90, "v": 40}}
# direction of each edge line's normal (pointing into the floor), degrees in the image; a fit outside lies along the
# arm or a cable, not along the surface's edge
LINE_ANGLE = {"red": lambda a: abs(a) >= 152, "blue": lambda a: 72 <= a <= 108, "yellow": lambda a: -108 <= a <= -72,
              "white": lambda a: -3 <= a <= 30}


class PlacementError(Exception):
    pass


# -- geometry of the targets (no images) -------------------------------------------------------------------------
def edge_points(surface, floor, where, shift=False):
    """Target cube centres along one surface, in arena cm. foot: on the floor beside the edge; surface: just outside.
    About CELL_CM apart; shift moves them by half a step (the repeat rounds fill the gaps)."""
    w, h = floor
    length = h if surface in ("red", "white") else w
    lo, hi = CUBE_CM / 2 + FOOT_GAP_CM, length - CUBE_CM / 2 - FOOT_GAP_CM
    n = max(2, int(round((hi - lo) / CELL_CM)) + 1)
    step = (hi - lo) / (n - 1)
    along = [lo + i * step for i in range(n)]
    if shift:
        along = [a + step / 2 for a in along[:-1]]
    off = CUBE_CM / 2 + FOOT_GAP_CM if where == "foot" else -ON_SURFACE_CM[surface]
    out = []
    for a in along:
        if surface == "white":
            out.append((off, a))
        elif surface == "red":
            out.append((w - off, a))
        elif surface == "blue":
            out.append((a, off))
        else:
            out.append((a, h - off))
    return [(round(x, 1), round(y, 1)) for x, y in out]


def wood_cells(floor):
    """Centres of the floor cells that are not part of the foot band, in arena cm."""
    w, h = floor
    nx, ny = max(1, int(round(w / CELL_CM))), max(1, int(round(h / CELL_CM)))
    sx, sy = w / nx, h / ny
    cells = [((i + 0.5) * sx, (j + 0.5) * sy) for j in range(ny) for i in range(nx)]
    band = CUBE_CM + FOOT_GAP_CM
    return [(round(x, 1), round(y, 1)) for x, y in cells if band <= x <= w - band and band <= y <= h - band]


def nearby(points, x, y, radius=CELL_CM):
    return sum(1 for px, py in points if (px - x) ** 2 + (py - y) ** 2 <= radius ** 2)


# -- image analysis ---------------------------------------------------------------------------------------------
def _mask(hsv, spec):
    import numpy as np
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.zeros(h.shape, bool)
    for lo, hi in spec["hue"]:
        m |= (h >= lo) & (h <= hi)
    m &= (s >= spec["s"]) & (v >= spec["v"])
    if "vmax" in spec:
        m &= v <= spec["vmax"]
    if "smax" in spec:
        m &= s <= spec["smax"]
    return m


def _robust_line(pts):
    import cv2
    import numpy as np
    if len(pts) < 40:
        return None
    pts = pts.astype(np.float32)
    keep = np.ones(len(pts), bool)
    for _ in range(4):
        vx, vy, x0, y0 = cv2.fitLine(pts[keep], cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        n = np.array([-vy, vx])
        res = np.abs((pts - [x0, y0]) @ n)
        keep = res < max(1.5, 2.5 * np.median(res[keep]))
        if keep.sum() < 40:
            return None
    p = pts[keep]
    if np.hypot(*(p.max(0) - p.min(0))) < 50 or keep.mean() < 0.5:
        return None
    return n, float(n @ [x0, y0])


def edge_lines(hsv):
    """Per surface (SIDES order) the line where it meets the wooden floor: (nx, ny, d) with n.p = d and n pointing
    into the floor, NaN where it was not found or lies in an impossible direction."""
    import cv2
    import numpy as np
    k5 = np.ones((5, 5), np.uint8)
    wood = cv2.morphologyEx(_mask(hsv, COL["wood"]).astype(np.uint8), cv2.MORPH_OPEN, k5)
    out = np.full((4, 3), np.nan)
    ys, xs = np.nonzero(wood)
    if len(xs) < 2000:
        return out, wood
    cen = np.array([xs.mean(), ys.mean()])
    wood_d = cv2.dilate(wood, k5)
    for si, c in enumerate(SIDES):
        m = ((hsv[..., 1] < 60) & (hsv[..., 2] > 150)) if c == "white" else _mask(hsv, COL[c])
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k5)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            continue
        b = 1 + int(np.argmax(st[1:, 4]))
        if st[b, 4] < 0.02 * m.size:
            continue
        surface = (lab == b).astype(np.uint8)
        band = cv2.dilate(surface, k5) & wood_d & (1 - surface) & wood
        py, px = np.nonzero(band)
        line = _robust_line(np.c_[px, py])
        if line is None:
            continue
        nn, d = line
        if nn @ cen - d < 0:
            nn, d = -nn, -d
        if LINE_ANGLE[c](float(np.degrees(np.arctan2(nn[1], nn[0])))):
            out[si] = (nn[0], nn[1], d)
    return out, wood


def cube_blobs(hsv, colour, kmax=4):
    """Cube-like blobs of the cube's colour, largest first: [(x, y, area)] in the 480x270 image."""
    import cv2
    import numpy as np
    m = cv2.morphologyEx(_mask(hsv, CUBE_COL[colour]).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 250 <= a <= 5500 and max(w, h) <= 2.0 * min(w, h) and a >= 0.5 * w * h and min(w, h) >= 12:
            out.append((float(cen[i][0]), float(cen[i][1]), int(a)))
    out.sort(key=lambda q: -q[2])
    return out[:kmax]


# Edge lines (SIDES order) with the arena at its marked place, 480x270 image: the median over the a0 sessions s04 and
# s10 (Training machine, 2026-11-30). Used until the camera has shown each edge itself; the camera is never moved.
REFERENCE_LINES = [[-0.9778, 0.2096, -297.88], [0.0082, 1.0, 52.10], [-0.0069, -1.0, -218.39], [0.9887, 0.1497, 181.14]]


class Arena:
    """The arena in the image: edge lines -> floor corners -> image <-> arena cm.

    The arm usually covers one edge (most often the white one, which is found in few frames). An edge that is not seen
    right now is carried along with the ones that are: it keeps its last known line, shifted by the movement of the
    visible edges (a shift, not a turn: after turning the arena, show every edge to the camera once)."""

    FRESH = 4.0        # s: an edge counts as seen now if it was fitted this recently
    KEEP = 12          # fits kept per edge
    STALE = 30.0       # s without any edge: the arena is not found

    def __init__(self, floor, reference=None):
        import numpy as np
        self.floor = floor
        self.fits = {s: [] for s in SIDES}   # (time, nx, ny, d)
        self.lines = np.array(reference or REFERENCE_LINES, float)   # what is believed now, SIDES order
        self.seen = {s: None for s in SIDES}                         # when each edge was last fitted itself
        self.H = self.Hinv = self.corners = None
        self.stamp = 0.0

    def add(self, lines, now):
        import numpy as np
        for si, s in enumerate(SIDES):
            if np.isfinite(lines[si][0]):
                self.fits[s].append((now, *[float(v) for v in lines[si]]))
            self.fits[s] = [f for f in self.fits[s] if now - f[0] <= self.FRESH][-self.KEEP:]
        self._solve(now)

    def _solve(self, now):
        import cv2
        import numpy as np
        fresh = {}
        for si, s in enumerate(SIDES):
            if len(self.fits[s]) >= 2:
                m = np.median(np.array([f[1:] for f in self.fits[s]]), axis=0)
                k = np.hypot(m[0], m[1])
                if k > 1e-6:
                    fresh[si] = m / k
        if fresh:
            # how far the visible edges have moved since the last belief: n.t = d_new - d_old, per edge
            A = np.array([self.lines[si][:2] for si in fresh])
            b = np.array([fresh[si][2] - self.lines[si][2] for si in fresh])
            t = np.zeros(2)
            if len(fresh) >= 2 and np.linalg.matrix_rank(A, tol=0.2) == 2:
                t = np.linalg.lstsq(A, b, rcond=None)[0]
            for si in range(4):
                if si in fresh:
                    self.lines[si] = fresh[si]
                    self.seen[SIDES[si]] = now
                elif np.hypot(*t) > 1.5:
                    self.lines[si][2] += float(self.lines[si][:2] @ t)
            self.stamp = now
        elif now - self.stamp > self.STALE:
            self.H = self.Hinv = self.corners = None
            return
        L = self.lines

        def cross(a, b):
            return np.linalg.solve(np.array([a[:2], b[:2]]), np.array([a[2], b[2]]))
        try:
            src = np.float32([cross(L[3], L[1]), cross(L[0], L[1]), cross(L[0], L[2]), cross(L[3], L[2])])
        except np.linalg.LinAlgError:
            return
        w, h = self.floor
        if cv2.contourArea(src) < 0.08 * SIZE[0] * SIZE[1] or not cv2.isContourConvex(src):
            return
        self.H = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        self.Hinv = np.linalg.inv(self.H)
        self.corners = src

    def carried(self, now):
        """Edges not seen themselves in the last minute (their line is carried along or the reference)."""
        return [s for s in SIDES if self.seen[s] is None or now - self.seen[s] > 60.0]

    def to_cm(self, x, y):
        import numpy as np
        if self.H is None:
            return None
        p = self.H @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def to_px(self, x, y):
        import numpy as np
        if self.Hinv is None:
            return None
        p = self.Hinv @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])


def locate(bgr, colour, arena, now):
    """Analyse one workspace frame: update the arena, find the cube. Returns (x_cm, y_cm, source) or None.
    A cube on the surface of its own colour is not found (same colour): the operator clicks on it instead. A test
    for "darker patch on the surface" was tried on the s08 demos (2026-11-30) and pointed at shading, not the cube."""
    import cv2
    import numpy as np
    hsv = cv2.cvtColor(cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    lines, wood = edge_lines(hsv)
    arena.add(lines, now)
    if arena.H is None:
        return None
    L = arena.lines
    own = SIDES.index(colour)
    for x, y, _ in cube_blobs(hsv, colour):
        d = L[:, 0] * x + L[:, 1] * y - L[:, 2]          # px inside the floor, per edge
        if d[own] < 4 or d.min() < -60:                  # on its own surface (not told apart by colour) or far outside the arena
            continue
        x0, x1, y0, y1 = int(max(0, x - 48)), int(min(SIZE[0], x + 48)), int(max(0, y - 48)), int(min(SIZE[1], y + 48))
        ring = wood[y0:y1, x0:x1].astype(float)
        ring[max(0, int(y) - 26 - y0):int(y) + 26 - y0, max(0, int(x) - 26 - x0):int(x) + 26 - x0] = np.nan   # not the cube itself
        if d.min() > 20 and np.nanmean(ring) < 0.10:   # well inside the floor a cube has floor around it (a lamp does not)
            continue
        return (*arena.to_cm(x, y), "camera")
    return None


# -- the guide --------------------------------------------------------------------------------------------------
class Guide:
    def __init__(self, settings_file, data_dir, floor=None, history_file=None, clock=time.time):
        self.settings_file, self.data = Path(settings_file), Path(data_dir)
        self.clock = clock
        self.floor = tuple(float(v) for v in (floor or FLOOR_CM))
        self.lock = threading.Lock()
        self.mode, self.colour, self.where, self.surface, self.pose = "off", "red", "foot", "red", "thumb"
        self.done = {}          # plan key -> number of targets done (saved demos)
        try:
            saved = json.loads(self.settings_file.read_text()).get(SETTING) or {}
            self.mode = saved.get("mode") if saved.get("mode") in MODES else "off"
            self.colour = saved.get("colour") if saved.get("colour") in COLOURS else "red"
            self.where = saved.get("where") if saved.get("where") in WHERE else "foot"
            self.surface = saved.get("surface") if saved.get("surface") in SIDES else "red"
            self.pose = saved.get("pose") if saved.get("pose") in POSES else "thumb"
            self.done = {k: int(v) for k, v in (saved.get("done") or {}).items()}
        except Exception:
            pass
        self.arena = Arena(self.floor)
        self.track = []         # (time, x, y, source) of the last sightings
        self.cube = None        # (x, y, source, time): where the cube rests
        self.clicked = None     # (x, y, time): set by the operator, wins until the cube is seen elsewhere
        self.rec = None         # the running or stopped recording: {"t0", "rows": [...]}
        self.last = None        # the stopped recording's rows, written at save
        self.message = ""
        self.history = []       # [{"c", "x", "y", "s", "k"}]: earlier sessions, measured on the Training machine
        self.failures = []      # [{"c", "x", "y", "p"}]: failed policy attempts
        self.history_note = ""
        try:
            h = json.loads(Path(history_file or Path(__file__).with_name("placement_history.json")).read_text())
            self.history, self.failures, self.history_note = h.get("grasps", []), h.get("policy_failures", []), h.get("note", "")
        except Exception:
            pass
        self._log_cache = (None, [])

    # -- settings ------------------------------------------------------------------------------
    def _save(self):
        update_settings(self.settings_file, **{SETTING: {"mode": self.mode, "colour": self.colour, "where": self.where,
                                                         "surface": self.surface, "pose": self.pose, "done": self.done}})

    def set(self, recording=False, **kw):
        if recording:
            raise PlacementError("Change the placement guide only between recordings.")
        checks = {"mode": MODES, "colour": COLOURS, "where": WHERE, "surface": SIDES, "pose": POSES}
        with self.lock:
            for k, v in kw.items():
                if k not in checks or v not in checks[k]:
                    raise PlacementError(f"Unknown {k}: {v}.")
                setattr(self, k, v)
            if "colour" in kw:
                self.track, self.cube, self.clicked = [], None, None
            self._save()
        return ""

    # -- targets -------------------------------------------------------------------------------
    def key(self):
        return "/".join([self.mode, self.colour, self.where] + ([self.surface] if self.where != "wood" else []) + ([self.pose] if self.mode == "recovery" else []))

    def points(self, colour=None):
        """All successful grasp positions known for a colour: earlier sessions + what APE logged."""
        colour = colour or self.colour
        return [(p["x"], p["y"]) for p in self.history if p["c"] == colour] + [(r["x"], r["y"]) for r in self.rows() if r["colour"] == colour and r["x"] is not None]

    def plan(self):
        """(targets of the current round [(x, y)], round number, done in this round) for the edge plans."""
        n_done = self.done.get(self.key(), 0)
        rnd, left = 0, n_done
        while True:
            pts = edge_points(self.surface, self.floor, self.where, shift=rnd % 2 == 1)
            if left < len(pts):
                return pts, rnd, left
            left -= len(pts)
            rnd += 1

    def target(self):
        if self.mode not in ("single", "recovery"):
            return None
        if self.where == "wood":
            pts = self.points()
            cells = wood_cells(self.floor)
            skip = self.done.get(self.key() + "/skip", 0)
            order = sorted(cells, key=lambda c: (nearby(pts, *c), c[1], c[0]))
            x, y = order[skip % len(order)]
            return {"x": x, "y": y, "index": None, "of": len(cells), "round": None, "count": nearby(pts, x, y),
                    "orientation": ORIENTATIONS[(self.done.get(self.key(), 0)) % 3], "label": f"least covered floor cell ({nearby(pts, x, y)} grasps within {CELL_CM:.0f} cm)"}
        pts, rnd, i = self.plan()
        x, y = pts[i]
        total = self.done.get(self.key(), 0)
        orient = ORIENTATIONS[total % 3]
        corner = self.where == "foot" and total % 4 == 3
        return {"x": x, "y": y, "index": i, "of": len(pts), "round": rnd + 1, "orientation": orient, "corner_first": corner,
                "label": f"{i + 1} of {len(pts)}, round {rnd + 1}"}

    def skip(self, step=1):
        with self.lock:
            k = self.key() + ("/skip" if self.where == "wood" else "")
            self.done[k] = max(0, self.done.get(k, 0) + step)
            self._save()
        return ""

    def restart(self):
        with self.lock:
            self.done.pop(self.key(), None)
            self.done.pop(self.key() + "/skip", None)
            self._save()
        return ""

    # -- camera --------------------------------------------------------------------------------
    def observe(self, bgr, now=None):
        """One workspace-camera frame (BGR, any size)."""
        if self.mode == "off":
            return
        now = self.clock() if now is None else now
        try:
            hit = locate(bgr, self.colour, self.arena, now)
        except Exception as exc:   # never let image analysis stop the page
            self.message = f"Cube search failed: {type(exc).__name__}: {exc}"
            return
        with self.lock:
            if hit:
                self.track.append((now, hit[0], hit[1], hit[2]))
            self.track = [t for t in self.track if now - t[0] <= 2.0]
            rest = self._rest(now)
            if rest:
                moved = self.cube is None or (rest[0] - self.cube[0]) ** 2 + (rest[1] - self.cube[1]) ** 2 > 1.0
                if self.clicked and (rest[0] - self.clicked[0]) ** 2 + (rest[1] - self.clicked[1]) ** 2 > 9.0 and now - self.clicked[2] > 2.0:
                    self.clicked = None      # the camera sees the cube somewhere else now
                self.cube = (rest[0], rest[1], rest[2], now)
                if moved and self.rec and self.rec.get("open") and self.mode == "continuous":
                    last = self.rec["rows"][-1] if self.rec["rows"] else None
                    if last is None or (last["x"] - rest[0]) ** 2 + (last["y"] - rest[1]) ** 2 > 9.0:
                        self.rec["rows"].append(self._row(rest[0], rest[1], rest[2], None, now))
            elif self.cube and now - self.cube[3] > 3.0 and not self.clicked:
                self.cube = None

    def _rest(self, now):
        """The cube's position if it has been in one place for the last 0.6 s: (x, y, source)."""
        seg = [t for t in self.track if now - t[0] <= 0.8]
        if len(seg) < 2 or seg[-1][0] - seg[0][0] < 0.4:
            return None
        xs, ys = sorted(t[1] for t in seg), sorted(t[2] for t in seg)
        if xs[-1] - xs[0] > 1.0 or ys[-1] - ys[0] > 1.0:
            return None
        return xs[len(xs) // 2], ys[len(ys) // 2], seg[-1][3]

    def click(self, u, v):
        """The operator points at the cube in the workspace image: u, v = position as a share of its width and height."""
        now = self.clock()
        p = self.arena.to_cm(float(u) * SIZE[0], float(v) * SIZE[1])
        if p is None:
            raise PlacementError("The arena is not found in the image yet: move the arm out of the view for a moment.")
        with self.lock:
            self.clicked = (p[0], p[1], now)
        return ""

    def position(self):
        """Where the cube is taken to be: (x, y, source) or None. A click wins over the camera."""
        if self.clicked:
            return self.clicked[0], self.clicked[1], "click"
        if self.cube:
            return self.cube[0], self.cube[1], self.cube[2]
        return None

    # -- recording -----------------------------------------------------------------------------
    def _row(self, x, y, source, target, now):
        off = None if target is None or x is None else round(((x - target["x"]) ** 2 + (y - target["y"]) ** 2) ** 0.5, 1)
        return {"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)), "mode": self.mode, "colour": self.colour,
                "where": self.where if self.mode != "continuous" else "", "surface": self.surface if self.mode != "continuous" and self.where != "wood" else "",
                "pose": self.pose if self.mode == "recovery" else "",
                "target": "" if not target or target.get("index") is None else target["index"] + 1, "of": target["of"] if target else "",
                "round": (target.get("round") or "") if target else "",
                "target_x": target["x"] if target else "", "target_y": target["y"] if target else "",
                "orientation": target["orientation"] if target else "",
                "x": None if x is None else round(x, 1), "y": None if y is None else round(y, 1), "source": source, "off_cm": off}

    def recording_started(self, started=None):
        if self.mode == "off":
            self.rec = None
            return
        now = started or self.clock()
        with self.lock:
            rows = []
            if self.mode in ("single", "recovery"):
                p, t = self.position(), self.target()
                rows.append(self._row(p[0] if p else None, p[1] if p else None, p[2] if p else "not seen", t, now))
            elif self.cube:
                rows.append(self._row(self.cube[0], self.cube[1], self.cube[2], None, now))
            self.rec = {"t0": now, "rows": rows, "open": True}

    def recording_stopped(self):
        with self.lock:
            if self.rec:
                self.rec["open"] = False
                self.last, self.rec = self.rec, None

    def demo_saved(self, session, demo):
        """Write the stopped recording's placements, move to the next target. Returns what goes into the demo's meta."""
        with self.lock:
            last, self.last = self.last, None
            if not last:
                return None
            rows = [dict(r, session=session, demo=demo) for r in last["rows"]]
            self._append(rows)
            if rows and rows[0]["mode"] in ("single", "recovery"):
                self.done[self.key()] = self.done.get(self.key(), 0) + 1
                self.clicked = None
                self._save()
            return {"floor_cm": list(self.floor), "cell_cm": CELL_CM, "placements": [{k: r[k] for k in LOG_COLUMNS if k not in ("session", "demo")} for r in rows]}

    def demo_discarded(self):
        with self.lock:
            self.last = None

    # -- log -----------------------------------------------------------------------------------
    @property
    def log_file(self):
        return self.data / "placements.csv"

    def _append(self, rows):
        if not rows:
            return
        try:
            self.data.mkdir(parents=True, exist_ok=True)
            new = not self.log_file.exists()
            with open(self.log_file, "a", newline="") as f:
                w = csv.DictWriter(f, LOG_COLUMNS, extrasaction="ignore", lineterminator="\n")
                if new:
                    w.writeheader()
                for r in rows:
                    w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in LOG_COLUMNS})
        except OSError as exc:
            self.message = f"The placement log could not be written: {exc}"
        self._log_cache = (None, [])

    def rows(self):
        """The log's lines, x and y as numbers (None if the cube was not seen)."""
        try:
            stamp = self.log_file.stat().st_mtime_ns
        except OSError:
            return []
        if self._log_cache[0] != stamp:
            out = []
            try:
                for r in csv.DictReader(open(self.log_file)):
                    try:
                        r["x"], r["y"] = float(r["x"]), float(r["y"])
                    except (TypeError, ValueError):
                        r["x"] = r["y"] = None
                    out.append(r)
            except OSError:
                pass
            self._log_cache = (stamp, out)
        return self._log_cache[1]

    # -- for the page --------------------------------------------------------------------------
    def info(self, session=None):
        now = self.clock()
        with self.lock:
            t = self.target()
            p = self.position()
            a = self.arena
            fresh = a.H is not None and now - a.stamp <= a.STALE
            out = {"mode": self.mode, "colour": self.colour, "where": self.where, "surface": self.surface, "pose": self.pose,
                   "pose_text": POSE_TEXT[self.pose], "floor_cm": list(self.floor), "cell_cm": CELL_CM, "cube_cm": CUBE_CM, "on_target_cm": ON_TARGET_CM,
                   "arena": {"found": fresh, "age": round(now - a.stamp, 1) if a.stamp else None, "carried": a.carried(now),
                             # arena cm -> image position as a share of width and height (row-major 3x3)
                             "cm_to_image": None if not fresh else [[float(v) for v in row] for row in _scaled(a.Hinv)]},
                   "cube": None if not p else {"x": round(p[0], 1), "y": round(p[1], 1), "source": p[2]},
                   "target": t, "targets": [], "message": self.message, "recording": bool(self.rec),
                   "run_rows": len(self.rec["rows"]) if self.rec else 0}
            if t and p:
                out["target"] = dict(t, off_cm=round(((p[0] - t["x"]) ** 2 + (p[1] - t["y"]) ** 2) ** 0.5, 1))
                out["target"]["on_target"] = out["target"]["off_cm"] <= ON_TARGET_CM
            if self.mode in ("single", "recovery") and self.where != "wood":
                pts, rnd, i = self.plan()
                out["targets"] = [{"x": x, "y": y, "done": k < i} for k, (x, y) in enumerate(pts)]
            rows = self.rows()
            out["session"] = [{"c": r["colour"], "x": r["x"], "y": r["y"], "m": r["mode"]} for r in rows if r["x"] is not None and (session is None or r["session"] == session)]
            out["logged"] = [{"c": r["colour"], "x": r["x"], "y": r["y"], "s": r["session"]} for r in rows if r["x"] is not None]
            out["counts"] = {"session": len(out["session"]), "logged": len(out["logged"]), "history": len(self.history)}
        return out

    def static(self):
        """What does not change while APE runs: the earlier sessions' grasps and the failed policy attempts."""
        return {"grasps": self.history, "policy_failures": self.failures, "note": self.history_note,
                "sides": list(SIDES), "colours": list(COLOURS), "where": list(WHERE), "modes": list(MODES), "poses": list(POSES)}


def _scaled(hinv):
    """cm -> pixel matrix turned into cm -> share of the image's width and height."""
    import numpy as np
    return np.diag([1.0 / SIZE[0], 1.0 / SIZE[1], 1.0]) @ hinv
