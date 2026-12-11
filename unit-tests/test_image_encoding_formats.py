"""The viewer image encoder writes the format it is asked for, or refuses.

``numpy_to_base64`` writes PNG or JPEG. A format it does not write is refused by name,
never encoded as PNG under the name the caller asked for: the caller labels the bytes
with that name (a MIME type, a file extension), so a substituted encoding would be
served mislabelled.
"""

from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from pivtools_gui.utils import ENCODED_IMAGE_FORMATS, numpy_to_base64

FRAME = np.arange(64, dtype=np.uint8).reshape(8, 8)
# The name PIL reports for each format the encoder writes.
PIL_NAMES = {"png": "PNG", "jpeg": "JPEG"}


@pytest.mark.parametrize("img_format", ENCODED_IMAGE_FORMATS)
def test_each_format_is_written_as_itself(img_format):
    encoded = base64.b64decode(numpy_to_base64(FRAME, img_format=img_format))
    assert Image.open(BytesIO(encoded)).format == PIL_NAMES[img_format]


@pytest.mark.parametrize("img_format", ["gif", "jpg", "JPEG", "", "tiff"])
def test_a_format_the_encoder_does_not_write_is_refused_by_name(img_format):
    with pytest.raises(ValueError) as refused:
        numpy_to_base64(FRAME, img_format=img_format)
    assert repr(img_format) in str(refused.value)
    assert all(name in str(refused.value) for name in ENCODED_IMAGE_FORMATS)
