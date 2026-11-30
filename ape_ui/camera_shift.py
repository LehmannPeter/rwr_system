"""Side (workspace) camera position check: how far the image has moved against the s04 reference.

The arena is moved on purpose, so its edges cannot tell a camera move. The robot's base plate is bolted to the
table and is always in view at the left edge of the workspace image, so its position in the image is the camera's.
Per frame a mask removes what changes there: the white arena wall (its edge is found as a straight line), cables
and the base LED. Two independent methods measure the shift of the plate against the reference crop in
camera_ref/: SIFT keypoints (translation by consensus) and ECC image alignment on gradient images. A measurement
counts only when both agree within camera_ref/ref.json "agree_px".

Validated on 2026-11-30 against the video archive (s01-s20, 93 evaluation runs; ~/rwr_task2/logs/station_check on
the Training machine): per video ECC and SIFT agree within 0.25 px (95 %), the plate's top edge and its screw holes
agree with them within 0.2 and 0.9 px, and a session's demos spread by at most 0.75 px. The same code as there
(camshift.py, methods A and B, left region); change both together.

Shifts are in pixels of the 960x540 image; positive = image content moved right / down. No ROS here.
"""
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

REF_DIR = Path(__file__).resolve().parent / "camera_ref"


# -- the estimator (as camshift.py) ----------------------------------------------------------------------------
def _cables(g8):
    """Long thin dark structures (cables): black-hat, then only elongated components; small holes and bolts stay."""
    bh = cv2.morphologyEx(g8, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    dark = ((bh > 22) | (g8 < 22)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark)
    out = np.zeros_like(dark)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area > 120 and max(w, h) > 25:
            out[lab == i] = 1
    return cv2.dilate(out, np.ones((7, 7), np.uint8))


def wall_line(g8, v, slope):
    """The white arena wall's left edge in the region as (x at y=0, dx/dy), or None. Candidates: Hough lines within
    about 12 degrees of the reference direction; the one with the largest brightness step (bright wall to its right)."""
    edges = cv2.Canny(cv2.GaussianBlur(g8, (5, 5), 0), 30, 90)
    th0 = float(np.arctan(-slope))   # Hough normal angle of the line x = a + b*y, b = -tan(theta)
    lines = cv2.HoughLines(edges, 1, np.pi / 360, 60, min_theta=float(th0 - 0.21), max_theta=float(th0 + 0.21))
    if lines is None:
        return None
    H, W = g8.shape
    ys = np.arange(5, H - 5, 3)
    best, best_score = None, 25.0
    for rho, th in lines[:40, 0]:
        if abs(np.cos(th)) < 1e-3:
            continue
        a, b = rho / np.cos(th), -np.tan(th)
        xs = a + b * ys
        ok = (xs > 8) & (xs < W - 8)
        if ok.sum() < 30:
            continue
        xi = xs[ok].astype(int); yi = ys[ok]
        right = np.median(np.stack([v[yi, np.clip(xi + d, 0, W - 1)] for d in (4, 6, 8)]), axis=0)
        left = np.median(np.stack([v[yi, np.clip(xi - d, 0, W - 1)] for d in (4, 6, 8)]), axis=0)
        score = float(np.median(right.astype(float) - left.astype(float)))
        if score > best_score:
            best, best_score = (a, b), score
    return best


def mask_of(bgr, slope):
    """1 where the pixel shows the fixed plate, base and table; 0 for the arena wall, cables and the base LED."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    g8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bad = _cables(g8)
    H, W = h.shape
    line = wall_line(g8, v, slope)
    if line is not None:
        yy, xx = np.mgrid[0:H, 0:W]
        bad[xx >= line[0] + line[1] * yy - 12] = 1
    led = ((h > 95) & (h < 135) & (s > 100) & (v > 80)).astype(np.uint8)
    bad |= cv2.dilate(led, np.ones((9, 9), np.uint8))
    return (1 - bad).astype(np.uint8)


_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))


def gray(bgr):
    return cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)


def to8(g):
    return _clahe.apply(np.clip(g, 0, 255).astype(np.uint8))


def _gm(a):
    return cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))


def coarse(ref_g, g, m):
    """Integer shift by normalised cross-correlation of gradient magnitudes (search +-20 px)."""
    P = 20
    r = cv2.matchTemplate(_gm(g) * m, _gm(ref_g)[P:-P, P:-P], cv2.TM_CCOEFF_NORMED)
    _, _, _, loc = cv2.minMaxLoc(r)
    return loc[0] - P, loc[1] - P


def method_ecc(ref_g, ref_valid, g, m, init=None):
    dx0, dy0 = coarse(ref_g, g, m) if init is None else (int(round(init[0])), int(round(init[1])))
    warp = np.array([[1, 0, dx0], [0, 1, dy0]], np.float32)
    rv = cv2.warpAffine(ref_valid, warp, (g.shape[1], g.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
    m = (m & cv2.erode(rv, np.ones((7, 7), np.uint8))).astype(np.uint8)
    if m.mean() < 0.1:
        return None
    a, b = (cv2.GaussianBlur(_gm(x), (0, 0), 1.0) for x in (ref_g, g))
    try:
        cc, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_TRANSLATION,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), m, 5)
    except cv2.error:
        return None
    return float(warp[0, 2]), float(warp[1, 2]), float(cc)


def method_sift(sift, ref_kp, ref_des, g, m):
    kp, des = sift.detectAndCompute(to8(g), m * 255)
    if des is None or ref_des is None or len(kp) < 4:
        return None
    pairs = cv2.BFMatcher().knnMatch(ref_des, des, k=2)
    d = np.array([np.subtract(kp[a[0].trainIdx].pt, ref_kp[a[0].queryIdx].pt) for a in pairs
                  if len(a) == 2 and a[0].distance < 0.75 * a[1].distance])
    if len(d) < 6:
        return None
    best = max(range(len(d)), key=lambda i: np.sum(np.linalg.norm(d - d[i], axis=1) < 1.5))
    inl = d[np.linalg.norm(d - d[best], axis=1) < 1.5]
    if len(inl) < 6:
        return None
    return float(inl[:, 0].mean()), float(inl[:, 1].mean()), len(inl)


# -- reference and one measurement -----------------------------------------------------------------------------
class CameraShift:
    def __init__(self, folder=REF_DIR):
        folder = Path(folder)
        self.cfg = json.loads((folder / "ref.json").read_text())
        self.region = self.cfg["region"]
        self.slope = float(self.cfg["wall_slope"])
        self.ref = cv2.imread(str(folder / "ref_left.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        self.valid = (cv2.imread(str(folder / "ref_left_valid.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        self.sift = cv2.SIFT_create(contrastThreshold=0.02)
        self.ref_kp, self.ref_des = self.sift.detectAndCompute(to8(self.ref), self.valid * 255)
        self._lock = threading.Lock()   # SIFT objects are not shared between threads

    def measure(self, bgr):
        """One frame (960x540 BGR) -> {"dx", "dy", "sift": [dx, dy, inliers], "ecc": [dx, dy, cc], "ok", "problem"}."""
        if bgr is None or bgr.shape[:2] != (540, 960):
            return {"ok": False, "problem": "no 960x540 workspace image"}
        x0, x1, y0, y1 = self.region
        r = bgr[y0:y1, x0:x1]
        m = mask_of(r, self.slope)
        if m.mean() < 0.15:
            return {"ok": False, "problem": "the base plate is covered (arm, cables or arena)"}
        g = gray(r)
        with self._lock:
            b = method_sift(self.sift, self.ref_kp, self.ref_des, g, m)
        a = method_ecc(self.ref, self.valid, g, m)
        if b and (not a or max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1.0):
            # the coarse search reaches +-20 px; for a larger move start ECC where SIFT found the plate
            a = method_ecc(self.ref, self.valid, g, m, init=b[:2])
        out = {"sift": [round(b[0], 2), round(b[1], 2), b[2]] if b else None,
               "ecc": [round(a[0], 2), round(a[1], 2), round(a[2], 3)] if a else None}
        if not b or not a or a[2] < 0.5:
            return {**out, "ok": False, "problem": "too little of the base plate visible"}
        if max(abs(a[0] - b[0]), abs(a[1] - b[1])) > float(self.cfg.get("agree_px", 1.0)):
            return {**out, "ok": False, "problem": "the two methods disagree"}
        return {**out, "ok": True, "dx": round(b[0], 2), "dy": round(b[1], 2), "problem": ""}

    def nearest(self, dx, dy):
        """(name, distance in px) of the known camera position (ref.json known_positions) closest to this shift."""
        best = min(self.cfg["known_positions"], key=lambda k: np.hypot(dx - k["dx"], dy - k["dy"]))
        return best["name"], float(np.hypot(dx - best["dx"], dy - best["dy"]))

    def known(self, dx, dy):
        """True when the shift is within warn_px of a camera position the training data was recorded at."""
        return self.nearest(dx, dy)[1] <= float(self.cfg.get("warn_px", 1.5))


# -- measurements over time ------------------------------------------------------------------------------------
class CameraWatch:
    """Keeps the measurements of the last minutes. status() for the page, window() for a demo's .meta.json."""

    KEEP_S = 900.0

    def __init__(self, shift=None, clock=time.time):
        self.shift, self.clock = shift, clock
        self.items = []          # (time, measurement)
        self._lock = threading.Lock()
        self.error = ""

    def add(self, result, t=None):
        t = self.clock() if t is None else t
        with self._lock:
            self.items.append((t, result))
            self.items = [x for x in self.items if x[0] > t - self.KEEP_S]

    def observe(self, bgr):
        try:
            self.add(self.shift.measure(bgr))
            self.error = ""
        except Exception as exc:   # never let the check break APE
            self.error = f"{type(exc).__name__}: {exc}"

    def _summary(self, items):
        good = [r for _, r in items if r.get("ok")]
        if not good:
            last = items[-1][1].get("problem", "") if items else ""
            return {"state": "unknown", "n": 0, "tried": len(items), "problem": last or "no workspace image"}
        dx = float(np.median([r["dx"] for r in good])); dy = float(np.median([r["dy"] for r in good]))
        name, dist = self.shift.nearest(dx, dy)
        known = dist <= float(self.shift.cfg.get("warn_px", 1.5))
        return {"state": "ok" if known else "outside", "dx": round(dx, 2), "dy": round(dy, 2), "n": len(good),
                "tried": len(items), "spread_px": round(float(max(np.ptp([r["dx"] for r in good]), np.ptp([r["dy"] for r in good]))), 2),
                "nearest_position": name, "distance_px": round(dist, 2), "at_known_position": known}

    def status(self, seconds=60.0):
        now = self.clock()
        with self._lock:
            items = [x for x in self.items if x[0] > now - seconds]
        out = self._summary(items)
        tr = self.shift.cfg["training_range"]
        out.update(reference=self.shift.cfg["reference"], known_positions=self.shift.cfg["known_positions"],
                   warn_px=self.shift.cfg.get("warn_px", 1.5), range={"dx": tr["dx"], "dy": tr["dy"]}, error=self.error)
        return out

    def window(self, t0, t1):
        """For a demo's .meta.json: the measurements taken while it was recorded (with 5 s on each side)."""
        with self._lock:
            items = [x for x in self.items if t0 - 5.0 <= x[0] <= t1 + 5.0]
        out = self._summary(items)
        tr = self.shift.cfg["training_range"]
        out.update(reference=self.shift.cfg["reference"], known_positions=self.shift.cfg["known_positions"],
                   warn_px=self.shift.cfg.get("warn_px", 1.5), training_range={"dx": tr["dx"], "dy": tr["dy"]},
                   method="camera_shift.py: SIFT on the robot base plate, checked by ECC")
        return out
