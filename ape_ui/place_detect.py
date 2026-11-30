"""Cube tracker for the Target panel (bonus subtask 2.3): which cube is in the hand, and when it was placed.

No ROS here. server.py feeds step() about 10 times per second with the wrist camera image, how closed the hand
command is and the current target colour. The rule is the one rwr_il's scripts/cube_track.py uses on recordings
(keep the numbers the same in both):

- Hand closed = mean of the commanded hand joints above CLOSED; open again = below OPEN.
- While the hand is closed, each wrist image votes for the cube colour that fills most of the zone under the
  fingers (if it fills more than HELD_SHARE of it). The cube in the hand is the colour with at least HELD_MAJORITY
  of the votes, and at least MIN_VOTES votes.
- When the hand opens: "placed" if the cube in the hand has the target colour and at least OWN_SHARE of the whole
  wrist image shows that colour (the hand is over the surface of that colour). Otherwise "wrong_cube" (a cube of
  another colour), "not_over_surface" (right cube, opened elsewhere: dropped or put down) or "empty" (no cube seen
  in the hand: an empty closing or a near-miss).

Measured on the teleoperated recordings s19 + s20 (2026-11-30, 98 hand openings): 93 of the 95 real releases are
"placed", none of the 3 other openings is. Not yet measured on policy runs.
"""
import numpy as np

COLOURS = ("red", "blue", "yellow")
SIZE = (480, 270)
# HSV (OpenCV, hue 0-180). The blue cube is teal and darker than the blue surface, hence the wide range.
COL = {"red": {"hue": [(0, 8), (172, 180)], "s": 150, "v": 70}, "blue": {"hue": [(88, 128)], "s": 90, "v": 40},
       "yellow": {"hue": [(21, 32)], "s": 200, "v": 130}}
SURFACE = {**COL, "blue": {"hue": [(95, 128)], "s": 120, "v": 50}}
CLOSED, OPEN = 0.36, 0.26
HELD_ZONE = (50, 200, 255, 400)   # y0, y1, x0, x1 in the 480x270 image
HELD_SHARE = 0.15
HELD_MAJORITY = 0.7
MIN_VOTES = 3
SKIP_FIRST = 3                    # frames after the closing that do not vote (the fingers are still closing)
OWN_SHARE = 0.20
EVENTS = ("placed", "wrong_cube", "not_over_surface", "empty")


def mask(hsv, spec):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.zeros(h.shape, bool)
    for lo, hi in spec["hue"]:
        m |= (h >= lo) & (h <= hi)
    return m & (s >= spec["s"]) & (v >= spec["v"])


def look(bgr):
    """(share of the grasp zone per cube colour, share of the whole image per surface colour) for a wrist image."""
    import cv2

    hsv = cv2.cvtColor(cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    y0, y1, x0, x1 = HELD_ZONE
    zone = hsv[y0:y1, x0:x1]
    return ([float(mask(zone, COL[c]).mean()) for c in COLOURS], [float(mask(hsv, SURFACE[c]).mean()) for c in COLOURS])


def hand_flex(hand_cmd):
    """How closed the hand command is: mean over its joints (rad), as rwr_il's grasp_events."""
    return float(np.mean(hand_cmd)) if hand_cmd is not None and len(hand_cmd) else None


class PlaceDetector:
    def __init__(self):
        self.closed = None        # None until the first hand value
        self.frames = 0           # steps since the closing
        self.votes = [0, 0, 0]
        self.own = [0.0, 0.0, 0.0]   # surface colour shares of the newest wrist image
        self.events = []          # every opening: {t, kind, cube, target, own_share, votes}
        self.counts = {k: 0 for k in EVENTS}

    def held(self):
        """Colour of the cube in the hand by the votes so far, or None."""
        total = sum(self.votes)
        if total < MIN_VOTES or max(self.votes) < HELD_MAJORITY * total:
            return None
        return COLOURS[int(np.argmax(self.votes))]

    def step(self, t, flex, wrist_bgr, target):
        """One step. flex: hand_flex(); wrist_bgr: the newest wrist image (BGR) or None; target: the commanded
        colour or None. Returns the event dict when the hand has just opened, else None."""
        if flex is None:
            return None
        zone = None
        if wrist_bgr is not None:
            zone, self.own = look(wrist_bgr)
        if self.closed is None:
            self.closed = flex >= CLOSED
            return None
        if not self.closed:
            if flex > CLOSED:
                self.closed, self.frames, self.votes = True, 0, [0, 0, 0]
            return None
        if flex >= OPEN:   # still closed
            self.frames += 1
            if zone is not None and self.frames >= SKIP_FIRST and max(zone) > HELD_SHARE:
                self.votes[int(np.argmax(zone))] += 1
            return None
        # the hand has just opened
        self.closed = False
        cube = self.held()
        own = self.own[COLOURS.index(cube)] if cube else 0.0
        if cube is None:
            kind = "empty"
        elif target is not None and cube != target:
            kind = "wrong_cube"
        elif own >= OWN_SHARE:
            kind = "placed"
        else:
            kind = "not_over_surface"
        event = {"t": t, "kind": kind, "cube": cube, "target": target, "own_share": round(own, 2), "votes": list(self.votes)}
        self.events = (self.events + [event])[-50:]
        self.counts[kind] += 1
        self.votes = [0, 0, 0]
        return event

    def info(self, now):
        last = self.events[-1] if self.events else None
        return {"hand_closed": bool(self.closed), "cube_in_hand": self.held() if self.closed else None,
                "counts": dict(self.counts),
                "last": None if last is None else {**last, "ago": round(now - last["t"], 1)}}
