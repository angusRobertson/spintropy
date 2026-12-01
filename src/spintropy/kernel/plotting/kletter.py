"""
Draws an academic journal style letter label in the top left corner
of the current axis set. The label is placed inside the plot box,
with its left edge and its cap line 10 points away from the left and
the top edge of the box, whatever the proportions of the figure or
of the axes. Syntax:

    kletter(letter_label, ax=None)

Parameters:

    letter_label - one-element character
                   string with the label

    ax           - optional matplotlib axes object; defaults
                   to the current axes (plt.gca())

Outputs:

    updates the current axis system

Note: the offsets are computed when the function is called, so the
      figure should already have its final size and a tiled layout
      all of its tiles; the label is stored as a fraction of the
      plot box and follows the axes if they are resized later. The
      label carries the gid 'kletter', and fig2tiles re-applies it
      to the retiled axes of a merged figure.

Translated from kletter.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kletter.m

"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import text_to_path
from matplotlib.transforms import ScaledTranslation


def kletter(letter_label: str, ax: Axes | None = None) -> None:
    """Draws a bold panel letter in the top left corner of the axes."""

    # Check consistency
    _grumble(letter_label)

    # Offset from the box edges, points
    edge_offset = 10

    # Rendered plot box of the current axes in points
    # DIV: d3e73e78cdfdb18c89bc8a
    if ax is None:
        ax = plt.gca()
    root_fig = ax.get_figure(root=True)
    parent_fig = ax.get_figure(root=False)
    plot_box = ax.get_position(original=False).transformed(parent_fig.transSubfigure)
    plot_box = plot_box.transformed(root_fig.dpi_scale_trans.inverted())
    box_width = 72 * plot_box.width
    box_height = 72 * plot_box.height

    # Label position as a fraction of the plot box
    label_x = edge_offset / box_width
    label_y = 1 - edge_offset / box_height

    # Cap height of the bold 16 point label font, points
    # DIV: 826e96105f1e0194857240
    label_font = FontProperties(weight='bold', size=16)
    _, glyph_height, glyph_descent = text_to_path.get_text_width_height_descent('H', label_font, ismath=False)
    cap_height = glyph_height - glyph_descent

    # Place the tagged label with its cap line at the top offset
    # DIV: c48060b6a589620218e6c7
    cap_shift = ScaledTranslation(0, -cap_height / 72, root_fig.dpi_scale_trans)
    ax.text(
        label_x,
        label_y,
        letter_label,
        transform=ax.transAxes + cap_shift,
        horizontalalignment='left',
        verticalalignment='baseline',
        fontproperties=label_font,
        gid='kletter',
    )


def _grumble(letter_label: str) -> None:
    """Consistency enforcement."""

    # letter_label must be a single character
    if (not isinstance(letter_label, str)) or (len(letter_label) != 1):
        raise ValueError('letter_label must be a one-element character string.')
