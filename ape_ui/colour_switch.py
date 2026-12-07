"""Colour switch: run a red-only policy when the cube is red, the all-colour policy otherwise (added 2026-12-04).

In a graded run of subtask 2.2 the cube is chosen at random before the run and stays the same for the whole run, and the
operator may not tell the policy its colour. Red-only policies placed far more red cubes on the robot than the all-colour
ones (0.79-0.83 vs 0.46-0.54 placed per attempt), while the all-colour policies are as good or better on blue and yellow.
So APE looks at the workspace camera when Start policy is pressed, decides the cube's colour, and starts the red policy
for a red cube; for a blue or yellow cube, and whenever the picture is unclear, it starts the all-colour policy.

The detector (frame_cubes, decide) is the one tested on the Training machine (logs/colour_switch/start_colour.py, change
both together). Tested there on the first frames after "start" of 253 uploaded robot trials and of 600 demo recordings:
0 wrong colours. Normal trials: 136 right and 1 unclear with 3, 5 or 10 frames; demos starting at the center pose: red
90/93, blue 33/34, yellow 39/39 right with 10 frames, the rest unclear. A blue or yellow cube was never taken for red.

Per frame (scaled to 480x270): for each colour, compact cube-sized blobs of the cube's colour whose centre lies on the
floor. The floor comes from the placement guide's reference arena edges (REFERENCE_LINES, widened by FLOOR_MARGIN px),
so no wood-colour test is needed (the wood looks different in daylight). Pixels of a colour beyond the edge of its own
slope are ignored, so a cube at the foot of its own slope keeps its floor-side part; if too little of it is left it is
not found. Over the frames: the colour found in most frames wins if it is found in at least MIN_FRAMES frames and in at
least MAJORITY of the frames where any cube was found; otherwise the colour is unclear (None).

Since 2026-12-07 a blue and a yellow specialist can be loaded as well (choose, `specialists`): a colour with its own
specialist starts that one; a colour without one, and an unclear colour, start the all-colour policy as before.

Limits: assumes the arena at its marked position; a red cube touching the red slope can come out unclear (and the
all-colour policy runs). No ROS here: the caller hands in camera frames."""
import time

import numpy as np

SIZE = (480, 270)
SIDES = ("red", "blue", "yellow", "white")
# placement.REFERENCE_LINES (s04 + s10) when the detector was tested; tests/test_colour_switch.py checks they still agree
REFERENCE_LINES = np.array([[-0.9778, 0.2096, -297.88], [0.0082, 1.0, 52.10], [-0.0069, -1.0, -218.39], [0.9887, 0.1497, 181.14]])
FLOOR_MARGIN = 25.0
# HSV (OpenCV, hue 0-180) of the cubes in the workspace camera
CUBE = {
    "red": {"hue": [(0, 8), (172, 180)], "s": 120, "v": 60},
    "yellow": {"hue": [(21, 34)], "s": 235, "v": 150},   # cube s 251-255; wood <= 209, a part on the wrist mount 181-219
    "blue": {"hue": [(88, 115)], "s": 90, "v": 50},
}
AREA = (150, 3500)          # px at 480x270; a cube on the floor is ~600-2000
MAX_ASPECT, MIN_FILL, MIN_SIDE = 2.2, 0.45, 10
MIN_FRAMES, MAJORITY = 3, 0.7
OWN_CUT, OWN_INSIDE = 3.0, 6.0   # px: mask cut this far inside the own-colour slope edge; blob centre at least this far inside

# At Start policy: decide after FIRST_FRAMES new frames (0.5 s at the camera's 10 frames per second); if that is unclear,
# look on up to MAX_FRAMES (1 s). With 5 frames the robot trials came out exactly as with 10; only starts with the arm
# low over the cube gain from more frames. No frames within MAX_WAIT_S: unclear.
FIRST_FRAMES, MAX_FRAMES, MAX_WAIT_S = 5, 10, 2.0
RED, OTHER = "red", "other"   # which policy runs
COLOURS = ("red", "blue", "yellow")   # since 2026-12-07 each colour may have its own specialist policy; OTHER is the fallback


def _mask(hsv, spec):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.zeros(h.shape, bool)
    for lo, hi in spec["hue"]:
        m |= (h >= lo) & (h <= hi)
    return m & (s >= spec["s"]) & (v >= spec["v"])


def on_floor(x, y, lines=REFERENCE_LINES, margin=FLOOR_MARGIN):
    return bool(np.all(lines[:, 0] * x + lines[:, 1] * y - lines[:, 2] > -margin))


_GRID = np.mgrid[0:SIZE[1], 0:SIZE[0]]


def frame_cubes(bgr):
    """{colour: (x, y, area) of the largest cube-like blob on the floor, or None} for one BGR frame of any size."""
    import cv2

    hsv = cv2.cvtColor(cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    out = {}
    yy, xx = _GRID
    for c, spec in CUBE.items():
        own = REFERENCE_LINES[SIDES.index(c)]
        m = _mask(hsv, spec) & ((own[0] * xx + own[1] * yy - own[2]) > OWN_CUT)    # a cube at its own slope keeps its floor-side part
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        best = None
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if not (AREA[0] <= a <= AREA[1] and min(w, h) >= MIN_SIDE and max(w, h) <= MAX_ASPECT * min(w, h) and a >= MIN_FILL * w * h):
                continue
            if x == 0 or y == 0 or x + w >= SIZE[0] or y + h >= SIZE[1]:
                continue                                                    # cut by the image border: a piece of something larger
            if not on_floor(*cen[i]) or own[0] * cen[i][0] + own[1] * cen[i][1] - own[2] < OWN_INSIDE:
                continue
            if best is None or a > best[2]:
                best = (float(cen[i][0]), float(cen[i][1]), int(a))
        out[c] = best
    return out


def decide(per_frame):
    """per_frame: list of frame_cubes results. -> (colour or None, {colour: frames found}, frames with any cube)."""
    votes = {c: 0 for c in CUBE}
    any_ = 0
    for f in per_frame:
        found = [c for c, b in f.items() if b]
        if found:
            any_ += 1
            for c in found:
                votes[c] += 1
    best = max(votes, key=votes.get)
    ok = votes[best] >= MIN_FRAMES and votes[best] >= MAJORITY * any_ and all(v < votes[best] for c, v in votes.items() if c != best)
    return (best if ok else None), votes, any_


def choose(colour, specialists=(RED,)):
    """Which policy runs for a detected colour: the colour's own specialist when one is loaded (`specialists`, default
    red only), OTHER (the all-colour policy) for every other colour and whenever the colour is unclear (None)."""
    return colour if colour in specialists else OTHER


def collect(latest, since=None, first=FIRST_FRAMES, most=MAX_FRAMES, max_wait=MAX_WAIT_S, sleep=time.sleep, clock=time.time,
            specialists=(RED,)):
    """Decide the cube colour from camera frames that arrive after `since` (default: now).

    latest() -> (arrival time, BGR image) of the newest frame, or None. Every frame is used once (by its arrival time).
    Decides after `first` frames; if that is unclear, goes on up to `most` frames; gives up after `max_wait` seconds.
    Returns {"colour", "policy", "votes", "frames", "frames_any", "seconds", "problem"}: colour None = unclear."""
    t0 = clock()
    since = t0 if since is None else since
    seen, per_frame, last = set(), [], None
    while True:
        item = latest()
        if item is not None and item[0] > since and item[0] not in seen and item[1] is not None:
            seen.add(item[0])
            per_frame.append(frame_cubes(item[1]))
            if len(per_frame) >= first:
                last = decide(per_frame)
                if last[0] is not None or len(per_frame) >= most:
                    break
        if clock() - t0 > max_wait:
            break
        sleep(0.02)
    colour, votes, any_ = last if last is not None else decide(per_frame)
    problem = ""
    if not per_frame:
        problem = "no workspace camera image arrived"
    elif len(per_frame) < first:
        problem = f"only {len(per_frame)} workspace camera images arrived in {max_wait:.0f} s"
        colour = None   # too few to trust
    elif colour is None:
        problem = "no single cube colour was clear"
    return {"colour": colour, "policy": choose(colour, specialists), "votes": votes, "frames": len(per_frame), "frames_any": any_,
            "seconds": round(clock() - t0, 2), "problem": problem}


class Watch:
    """What the switch would choose now, for the page: frame_cubes on a frame now and then, decided over the last ones."""

    def __init__(self, keep=MAX_FRAMES, max_age=3.0):
        self.keep, self.max_age = keep, max_age
        self.results = []   # (time, frame_cubes result)

    def observe(self, bgr, t=None):
        t = time.time() if t is None else t
        self.results = [r for r in self.results if t - r[0] <= self.max_age][-(self.keep - 1):] + [(t, frame_cubes(bgr))]

    def clear(self):
        self.results = []

    def info(self, now=None, specialists=(RED,)):
        now = time.time() if now is None else now
        recent = [r for t, r in self.results if now - t <= self.max_age]
        if not recent:
            return None
        colour, votes, any_ = decide(recent)
        return {"colour": colour, "policy": choose(colour, specialists), "votes": votes, "frames": len(recent), "frames_any": any_}
