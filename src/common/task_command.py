"""Target-colour command for the bonus subtask (2.3): several cubes, the colour to relocate given as text.

APE publishes the command as plain text on TOPIC while the feature is on. The logger records it, the
synchronisation turns it into a one-hot vector per frame (observations/task_onehot) and the inference node
builds the same vector from the text it receives, so training and deployment read the command the same way.

Pure Python with no dependencies: imported by syncronize_data.py on the Training machine (no ROS there),
by APE and by the inference node.
"""
import re

TOPIC = "/task_description"
COLOURS = ("red", "blue", "yellow")   # order of the one-hot vector; the training config stores the order it used
DATAKEY = "task_onehot"               # processed files: observations/task_onehot, float32, one row per frame


def parse_colour(text, classes=COLOURS):
    """The colour a command names, or None when it names none or more than one.

    Case and punctuation are ignored and only whole words count: "Pick the BLUE cube." -> "blue",
    "blue" -> "blue", "reddish" -> None, "red or blue" -> None.
    """
    words = set(re.findall(r"[a-z]+", str(text or "").lower()))
    found = [c for c in classes if c in words]
    return found[0] if len(found) == 1 else None


def one_hot(colour, classes=COLOURS):
    """[1, 0, 0] for the first class, ...; all zeros for None or an unknown colour."""
    return [1.0 if colour == c else 0.0 for c in classes]
