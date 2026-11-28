"""Optional Gill Sans support.

The manuscript's figures are typeset in Gill Sans, a commercial font that is
NOT redistributed with this package. If Gill-Sans-Regular.ttf (and optionally
Gill-Sans-SemiBold.ttf) is available — either in the package's fonts/
directory or in a directory named by the OSS_FONT_DIR environment variable —
figures render with it; otherwise the matplotlib default font is used.
All data, statistics, and layout logic are identical either way.
"""
import os

from matplotlib import font_manager
from matplotlib.font_manager import FontProperties

PKG = os.path.dirname(os.path.abspath(__file__))
_SEARCH_DIRS = [os.environ.get("OSS_FONT_DIR", ""), os.path.join(PKG, "fonts")]


def _find(name):
    for d in _SEARCH_DIRS:
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return None


_REGULAR = _find("Gill-Sans-Regular.ttf")
_SEMIBOLD = _find("Gill-Sans-SemiBold.ttf")

for _p in (_REGULAR, _SEMIBOLD):
    if _p:
        font_manager.fontManager.addfont(_p)

GILL_FAMILY = (font_manager.FontProperties(fname=_REGULAR).get_name()
               if _REGULAR else None)


def gill(size, semibold=False):
    """FontProperties for the given size; matplotlib default if the font
    files are not available."""
    path = _SEMIBOLD if semibold else _REGULAR
    if path:
        return FontProperties(fname=path, size=size)
    return FontProperties(size=size)
