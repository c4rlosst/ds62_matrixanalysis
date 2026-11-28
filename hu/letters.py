"""Rasterize capital letters onto a coarse gray-level grid, as in Section V-B.

The original input was a 2-inch Duro stencil letter digitized on a 16 x 16
matrix with levels 0, 2, 4, 6, 8.  That artwork is not available, so letters are
drawn from a TrueType font.  The font is placed in a field of n x n cells, mapped
through an arbitrary similarity transform, area-averaged and quantized to five
levels (coverage 0..1 -> 0, 2, 4, 6, 8).
"""
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

import matplotlib

FONT_PATH = os.path.join(os.path.dirname(matplotlib.__file__),
                         "mpl-data", "fonts", "ttf", "DejaVuSans-Bold.ttf")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LEVELS = np.array([0, 2, 4, 6, 8])
_GLYPH_HEIGHT_PX = 360
_cache = {}


@dataclass(frozen=True)
class LetterStyle:
    """Free parameters of the renderer (fitted on M and W only, see
    scripts/calibrate_font.py)."""
    height: float = 11.0     # letter height in cells, for a 16-cell field
    condense: float = 0.75   # horizontal squeeze applied to the glyph
    stroke: float = 0.03     # extra stroke weight as a fraction of letter height


def glyph_mask(letter, stroke):
    """Anti-aliased glyph image (float 0..1) cropped to its bounding box, plus the
    row of the image that is the vertical centre of the cap-height band and the
    cap height in pixels (taken from 'H'), so letters with overshoot or a
    descender are not stretched to a common bounding-box height."""
    key = (letter, round(stroke, 4))
    if key not in _cache:
        font = ImageFont.truetype(FONT_PATH, _GLYPH_HEIGHT_PX)
        size = _GLYPH_HEIGHT_PX * 2
        base = int(_GLYPH_HEIGHT_PX * 1.3)
        sw = int(round(stroke * _GLYPH_HEIGHT_PX * 0.5))

        def draw(ch):
            canvas = Image.new("L", (size, size), 0)
            ImageDraw.Draw(canvas).text((int(_GLYPH_HEIGHT_PX * 0.3), base), ch, font=font,
                                        fill=255, anchor="ls", stroke_width=sw, stroke_fill=255)
            return np.asarray(canvas, dtype=float) / 255.0

        arr = draw(letter)
        h_rows = np.nonzero(draw("H").max(axis=1) > 0.5)[0]
        cap_top, cap_bottom = h_rows.min(), h_rows.max()
        ys, xs = np.nonzero(arr > 0.5)
        y0, x0 = ys.min(), xs.min()
        crop = arr[y0:ys.max() + 1, xs.min():xs.max() + 1]
        _cache[key] = (crop, (cap_top + cap_bottom) / 2 - y0, cap_bottom - cap_top + 1.0)
    return _cache[key]


def coverage(letter, style, n=16, theta=0.0, size=1.0, shift=(0.0, 0.0), supersample=8):
    """Fraction of each of the n x n cells covered by the letter (0..1).

    The cap height spans style.height cells (for a 16-cell field) and the cap
    band is centred in the field.  theta rotates about the centre of the field
    (radians, counter-clockwise on screen), size scales the letter, shift moves
    it by (dx, dy) cells expressed for a 16-cell field and scaled with the field.
    """
    g, cap_mid, cap_h = glyph_mask(letter, style.stroke)
    gh, gw = g.shape
    k = n / 16.0
    h_cells = style.height * k * size          # cap height in cells
    s = cap_h / h_cells                        # glyph pixels per cell, vertical
    sx = s / style.condense                    # horizontal squeeze
    ss = supersample
    u = (np.arange(n * ss) + 0.5) / ss         # field coordinates, cell units
    U, V = np.meshgrid(u, u)
    cx, cy = n / 2 + shift[0] * k, n / 2 + shift[1] * k
    c, sn = np.cos(theta), np.sin(theta)
    du, dv = U - cx, V - cy
    ru = c * du + sn * dv                      # undo the rotation
    rv = -sn * du + c * dv
    gx = ru * sx + gw / 2 - 0.5
    gy = rv * s + cap_mid - 0.5
    img = map_coordinates(g, [gy.ravel(), gx.ravel()], order=1, cval=0.0).reshape(U.shape)
    return img.reshape(n, ss, n, ss).mean(axis=(1, 3))


def quantize(cov):
    """Coverage -> the paper's gray levels 0, 2, 4, 6, 8."""
    return LEVELS[np.clip(np.rint(cov * 4).astype(int), 0, 4)]


def render(letter, style=LetterStyle(), n=16, **kw):
    return quantize(coverage(letter, style, n=n, **kw))


def random_render(letter, style, n, rng, mode, supersample=8):
    """One random digitization of a letter.

    mode 'shift'      : translation only (+-1.5 cells at n = 16)
    mode 'similarity' : translation, rotation in [0, 2 pi) and size in [0.6, 1.0]
                        (shrunk further, if needed, so nothing leaves the field)
    """
    shift = tuple(rng.uniform(-1.5, 1.5, 2))
    theta = rng.uniform(0, 2 * np.pi) if mode == "similarity" else 0.0
    size = rng.uniform(0.6, 1.0) if mode == "similarity" else 1.0
    while True:
        cov = coverage(letter, style, n=n, theta=theta, size=size, shift=shift,
                       supersample=supersample)
        edge = cov[0].sum() + cov[-1].sum() + cov[:, 0].sum() + cov[:, -1].sum()
        if edge == 0 or mode == "shift":
            return quantize(cov)
        size *= 0.93
