"""The pages of a PDF, as pictures for a Vision model (MLX-248).

macOS draws them, in another process: a damaged file cannot stop Nadir. Nothing is written on the disk.
"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import subprocess
import sys
from typing import Any

from django.conf import settings
from PIL import Image

LONGEST_SIDE = 1600  # Small letters stay readable.
_LONGEST_WAIT = 60
_CROP_BOX = 1
_RGB_WITHOUT_ALPHA = 5
_UNREADABLE = "This PDF cannot be read. It may be damaged."
_LOCKED = "This PDF has a password. Save it without one, then try again."


def pages_of(pdf: bytes, most: int) -> dict[str, Any]:
    """The first ``pages`` of a file, and the ``total``.

    Raises:
        ValueError: with a message for the user.
    """
    try:
        answer = subprocess.run(
            [sys.executable, "-m", "orchestrator.pdf_pages", str(most)],
            input=pdf, capture_output=True, timeout=_LONGEST_WAIT, check=True, cwd=settings.BASE_DIR,
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError("This PDF takes too long to read. Try with fewer pages.") from error
    except subprocess.CalledProcessError as error:
        raise ValueError(_UNREADABLE) from error
    found = json.loads(answer.stdout)
    if "error" in found:
        raise ValueError(found["error"])
    return found


# --- In the other process ---


class _Rect(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("x", "y", "width", "height")]


class _Transform(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("a", "b", "c", "d", "tx", "ty")]


def _core_graphics() -> Any:
    """The part of macOS that draws, with the types of the functions used here."""
    library = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    pointer, size, number = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double
    for name, result, given in (
        ("CGDataProviderCreateWithData", pointer, (pointer, ctypes.c_char_p, size, pointer)),
        ("CGPDFDocumentCreateWithProvider", pointer, (pointer,)),
        ("CGPDFDocumentIsUnlocked", ctypes.c_bool, (pointer,)),
        ("CGPDFDocumentGetNumberOfPages", size, (pointer,)),
        ("CGPDFDocumentGetPage", pointer, (pointer, size)),
        ("CGPDFPageGetBoxRect", _Rect, (pointer, ctypes.c_int)),
        ("CGPDFPageGetRotationAngle", ctypes.c_int, (pointer,)),
        ("CGPDFPageGetDrawingTransform", _Transform, (pointer, ctypes.c_int, _Rect, ctypes.c_int, ctypes.c_bool)),
        ("CGColorSpaceCreateDeviceRGB", pointer, ()),
        ("CGBitmapContextCreate", pointer, (pointer, size, size, size, size, pointer, ctypes.c_uint32)),
        ("CGContextScaleCTM", None, (pointer, number, number)),
        ("CGContextConcatCTM", None, (pointer, _Transform)),
        ("CGContextDrawPDFPage", None, (pointer, pointer)),
        ("CGContextRelease", None, (pointer,)),
    ):
        function = getattr(library, name)
        function.restype, function.argtypes = result, given
    return library


def _draw(graphics: Any, page: int) -> str:
    box = graphics.CGPDFPageGetBoxRect(page, _CROP_BOX)
    is_turned = graphics.CGPDFPageGetRotationAngle(page) % 180 != 0
    width, height = (box.height, box.width) if is_turned else (box.width, box.height)
    scale = LONGEST_SIDE / max(width, height)
    columns, rows = max(1, round(width * scale)), max(1, round(height * scale))
    pixels = ctypes.create_string_buffer(b"\xff" * (columns * rows * 4), columns * rows * 4)  # White paper.
    context = graphics.CGBitmapContextCreate(
        pixels, columns, rows, 8, columns * 4, graphics.CGColorSpaceCreateDeviceRGB(), _RGB_WITHOUT_ALPHA,
    )
    graphics.CGContextScaleCTM(context, scale, scale)
    graphics.CGContextConcatCTM(context, graphics.CGPDFPageGetDrawingTransform(page, _CROP_BOX, _Rect(0, 0, width, height), 0, True))
    graphics.CGContextDrawPDFPage(context, page)
    graphics.CGContextRelease(context)
    picture = io.BytesIO()
    Image.frombuffer("RGB", (columns, rows), pixels.raw, "raw", "RGBX", 0, 1).save(picture, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(picture.getvalue()).decode()


def _read(pdf: bytes, most: int) -> dict[str, Any]:
    graphics = _core_graphics()
    document = graphics.CGPDFDocumentCreateWithProvider(graphics.CGDataProviderCreateWithData(None, pdf, len(pdf), None))
    if not document:
        return {"error": _UNREADABLE}
    if not graphics.CGPDFDocumentIsUnlocked(document):
        return {"error": _LOCKED}
    total = graphics.CGPDFDocumentGetNumberOfPages(document)
    pages = [graphics.CGPDFDocumentGetPage(document, number + 1) for number in range(min(most, total))]
    return {"pages": [_draw(graphics, page) for page in pages if page], "total": total}


if __name__ == "__main__":
    print(json.dumps(_read(sys.stdin.buffer.read(), int(sys.argv[1]))))
