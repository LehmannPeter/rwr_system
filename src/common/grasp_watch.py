"""Failed-grasp check for a running policy (added 2026-12-07): after several failed grasps in a row, go back to the
start pose and let the policy begin again from there.

No ROS here. The inference node (experiments/model_inference_node.py) calls GraspWatch.step() once per published
policy step and, when `due`, moves the arm with step_toward() (launch argument grasp_fail_reset:=N, 0 = off).

How a grasp is judged (the rule of the 29 Nov 2026 policy runs, 665 closings; a fit to this hand and cube):

- A grasp attempt is one hand closing: the mean of the commanded hand joints rises above CLOSED and later falls
  below OPEN (the numbers of ape_ui/place_detect.py; keep them the same).
- The cube was held if the thumb motor (joint THUMB_JOINT) drew more than HELD_MA for at least HELD_STEPS policy
  steps of the closing (held 906 +- 103 mA, empty 127 +- 90 mA on that day), and still did at most LOST_STEPS steps
  before the opening. Otherwise the attempt failed: the hand closed on nothing, or the cube was lost on the way.
- Without motor currents (none arriving, or older than the node allows) for more than half of a closing, the
  attempt is not judged: it neither counts as failed nor ends a row of failures. Missing data never sends the arm back.

What it cannot see: a pass over the cube without closing the hand (no attempt), and a cube released next to the
surface (held and opened counts as good).

On the saved robot runs up to 2026-12-07 (395 runs, 4008 closings, 25 % failed): after three failures in a row the
next closing held the cube in 36 % of cases, after four in 30 %, against 75 % overall.
"""
import numpy as np
from scipy.spatial.transform import Rotation

CLOSED, OPEN = 0.36, 0.26
THUMB_JOINT = 1
HELD_MA, HELD_STEPS, LOST_STEPS = 500.0, 5, 8
OUTCOMES = ("held", "failed", "unknown")


class GraspWatch:
    def __init__(self, fails_in_a_row):
        self.limit = int(fails_in_a_row)   # 0 or less: never due
        self.counts = {k: 0 for k in OUTCOMES}
        self.reset()

    def reset(self):
        """A new policy start: forget the hand state and the row of failures (the totals stay)."""
        self.closed = None      # None until the first hand value
        self.streak = 0         # failed attempts in a row
        self._steps = self._seen = self._held = 0
        self._last_high = None

    def clear_streak(self):
        """The arm went back to the start pose: the count of failures in a row starts again."""
        self.streak = 0

    @property
    def due(self):
        return self.limit > 0 and self.streak >= self.limit

    def step(self, flex, thumb_ma):
        """One policy step. flex: mean of the commanded hand joints (rad); thumb_ma: current of the thumb motor in mA,
        or None when no fresh value is there. Returns "held", "failed" or "unknown" when the hand has just opened,
        else None."""
        if flex is None:
            return None
        if self.closed is None:   # a run that starts with the hand closed: that closing is not an attempt
            self.closed = flex >= CLOSED
            self._steps = self._seen = self._held = 0
            self._last_high = None
            self._judge = not self.closed
            return None
        if not self.closed:
            if flex > CLOSED:
                self.closed, self._judge = True, True
                self._steps = self._seen = self._held = 0
                self._last_high = None
            return None
        self._steps += 1
        if thumb_ma is not None:
            self._seen += 1
            if abs(thumb_ma) > HELD_MA:
                self._held += 1
                self._last_high = self._steps
        if flex >= OPEN:   # still closed
            return None
        self.closed = False
        if not self._judge:
            return None
        if self._seen * 2 < self._steps:
            outcome = "unknown"
        elif self._held >= HELD_STEPS and self._steps - self._last_high <= LOST_STEPS:
            outcome = "held"
        else:
            outcome = "failed"
        self.counts[outcome] += 1
        if outcome == "held":
            self.streak = 0
        elif outcome == "failed":
            self.streak += 1
        return outcome


def step_toward(current, target, max_m, max_rad):
    """The next arm command on the way from the measured pose to the target: at most max_m and max_rad away from the
    measured pose, so a stalled arm cannot collect commands further along the path. Poses are [x, y, z, qx, qy, qz, qw].
    Returns (pose to command, distance left in m, angle left in rad)."""
    current, target = np.asarray(current, dtype=np.float64), np.asarray(target, dtype=np.float64)
    offset = target[:3] - current[:3]
    distance = float(np.linalg.norm(offset))
    rotation = Rotation.from_quat(current[3:])
    correction = (Rotation.from_quat(target[3:]) * rotation.inv()).as_rotvec()
    angle = float(np.linalg.norm(correction))
    if distance > max_m:
        offset = offset * (max_m / distance)
    if angle > max_rad:
        correction = correction * (max_rad / angle)
    quaternion = (Rotation.from_rotvec(correction) * rotation).as_quat()
    return np.concatenate([current[:3] + offset, quaternion]), distance, angle
