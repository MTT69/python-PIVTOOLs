"""The version of the rules PIVTOOLs' flips and rotations follow.

Version 2: each flip and rotation is one map of the plane applied to positions,
velocities and stresses together. Earlier versions moved the arrays and left the
velocity components (and, for a flip, the coordinates) as they were, so the same
list of names meant a different transform. A file a transform writes records the
version (``pivtools_gui.transforms.transform_operations``); so does the transforms
block of config.yaml, beside the camera lists it was saved with.
"""

TRANSFORM_RULES_VERSION = 2

# The key of the transforms block of config.yaml recording the rules its camera
# lists were saved under.
TRANSFORMS_RULES_VERSION_KEY = "rules_version"

# Why a camera list saved without the current version is refused, said where the list
# is read or written beside it.
OLDER_TRANSFORM_LIST = (
    "this transform list was saved by an older PIVTOOLs, whose flips and rotations "
    "moved only the arrays: clear it and set the transforms again"
)
