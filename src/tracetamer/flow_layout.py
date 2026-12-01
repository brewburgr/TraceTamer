# TraceTamer: extract and analyse events from solid-state nanopore current traces.
# Copyright (C) 2024-2026 Simon Brauburger, Max K. Earle, James Barrett
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more
# details.
#
# You should have received a copy of the GNU Affero General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A horizontal layout that wraps onto further rows when the space runs short.

The motivation is a layout's *minimum* width. A ``QHBoxLayout`` demands the sum
of its children's minimum widths, so a row of control panels makes the whole
window unusable on any screen narrower than that sum -- and that sum grows with
the platform's default font size, which is why a row that fits a 2560-wide
desktop at 9pt can overflow a 1440-wide laptop at 13pt.

This layout asks only for its widest single child and wraps the rest onto
further rows, so the same code serves either machine with nothing to tune per
platform. Within a row the leftover space is shared out by stretch factor, so a
row that does fit on one line looks as it would under ``QHBoxLayout``.
"""

from PyQt6.QtCore import QRect, QSize, Qt
from PyQt6.QtWidgets import QLayout


class FlowLayout(QLayout):
    """Lays items out left to right, starting a new row when one is full."""

    def __init__(self, parent=None, margin=0, spacing=-1):
        super().__init__(parent)
        self._items = []
        # Parallel to _items: QLayout has no per-item stretch of its own.
        self._stretches = []
        self.setContentsMargins(margin, margin, margin, margin)
        self.setSpacing(spacing)

    # -- QLayout plumbing ------------------------------------------------

    def add(self, widget, stretch=0):
        """Append a widget, optionally taking a share of each row's slack.

        Named ``add`` rather than ``addWidget`` so that the base class's own
        calls into ``addWidget`` keep their original signature.
        """
        self.addWidget(widget)
        self._stretches[-1] = stretch

    def addItem(self, item):
        self._items.append(item)
        self._stretches.append(0)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index):
        if 0 <= index < len(self._items):
            self._stretches.pop(index)
            return self._items.pop(index)
        return None

    def expandingDirections(self):
        # Wrapping already uses all the width on offer, and the height is
        # whatever the rows need, so the layout asks to grow in neither.
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    # -- sizing ----------------------------------------------------------

    def sizeHint(self):
        """The one-row size: what the layout would like if given the room."""
        width = 0
        height = 0
        for index, item in enumerate(self._items):
            hint = item.sizeHint()
            width += hint.width() + (self.spacing() if index else 0)
            height = max(height, hint.height())
        return self._with_margins(QSize(width, height))

    def minimumSize(self):
        """The widest single item -- never the sum, which is the whole point."""
        width = 0
        height = 0
        for item in self._items:
            minimum = item.minimumSize()
            width = max(width, minimum.width())
            height = max(height, minimum.height())
        return self._with_margins(QSize(width, height))

    def _with_margins(self, size):
        left, top, right, bottom = self.getContentsMargins()
        return QSize(size.width() + left + right, size.height() + top + bottom)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        height = self._do_layout(rect, test_only=False)
        # QSplitter and QScrollArea do not both honour heightForWidth, so the
        # rows the wrap actually produced are also pushed onto the container as
        # a hard minimum. Monotone in the width, so this settles immediately.
        # Only when this layout is the container's own: as a nested layout it
        # would otherwise clobber a minimum that its siblings also depend on.
        parent = self.parentWidget()
        if parent is None or parent.layout() is not self:
            return
        if parent.minimumHeight() != height:
            parent.setMinimumHeight(height)

    # -- the wrap itself -------------------------------------------------

    @staticmethod
    def _wanted(item):
        """What an item needs, in the space a widget is actually given.

        Two corrections to the item's own size hint, both of which otherwise
        leave a panel's contents overlapping:

        A QWidgetItem reports its hint in "layout item" space, which the macOS
        style declares up to 16px smaller than the widget it stands for so that
        native controls align. Setting the item's geometry does not add that
        back, so a layout which both measures and places in layout-item space
        gives every widget less than it asked for. Qt's own layouts report
        widget space -- a QHBoxLayout asks 137px where its item says 121 -- so
        this reports widget space too, and places widgets directly.

        And a widget whose size policy discards its preferred size reports a
        hint of nothing at all, so its own minimum has to be the floor.
        """
        widget = item.widget()
        if widget is None:
            hint = item.sizeHint()
        elif widget.isHidden():
            return QSize(0, 0)
        else:
            hint = item.sizeHint().expandedTo(
                widget.sizeHint().expandedTo(widget.minimumSizeHint())
            )
        minimum = item.minimumSize()
        return QSize(
            max(hint.width(), minimum.width()), max(hint.height(), minimum.height())
        )

    def _rows(self, available):
        """Group the items greedily into rows of at most `available` width.

        Each row is a list of (item, stretch) pairs with the width its items
        asked for. A row always holds at least one item, so an item wider than
        the whole row overhangs rather than vanishing.
        """
        spacing = self.spacing()
        rows = []
        current = []
        used = 0
        for item, stretch in zip(self._items, self._stretches):
            wanted = self._wanted(item).width()
            needed = wanted if not current else used + spacing + wanted
            if current and needed > available:
                rows.append((current, used))
                current, used = [(item, stretch)], wanted
            else:
                current.append((item, stretch))
                used = needed
        if current:
            rows.append((current, used))
        return rows

    def _do_layout(self, rect, test_only):
        """Place every item, returning the height the rows need unstretched.

        The height returned is the natural one, whatever height the rows were
        actually given, so that reporting it as the container's minimum cannot
        ratchet upwards.
        """
        left, top, right, bottom = self.getContentsMargins()
        if not self._items:
            return top + bottom
        available = max(0, rect.width() - left - right)
        spacing = self.spacing()
        rows = self._rows(available)
        # One height for the whole row, so panels beside each other line up.
        heights = [
            max(self._wanted(item).height() for item, _ in row) for row, _ in rows
        ]
        natural = sum(heights) + spacing * (len(rows) - 1) + top + bottom
        if not test_only:
            stretched = self._row_heights(rows, heights, rect.height() - natural)
            y = rect.y() + top
            for (row, used), height in zip(rows, stretched):
                x = rect.x() + left
                for (item, _), width in zip(row, self._row_widths(row, used, available)):
                    self._place(item, QRect(x, y, width, height))
                    x += width + spacing
                y += height + spacing
        return natural

    @staticmethod
    def _row_heights(rows, heights, surplus):
        """Share height left over by the rows that can use it.

        Without this the rows keep their natural height and the space a
        container is given beyond that goes unused -- so dragging the splitter
        above the plots would not actually enlarge the file list beneath it.
        """
        if surplus <= 0:
            return heights
        growable = [
            index
            for index, (row, _) in enumerate(rows)
            if any(
                item.maximumSize().height() > item.sizeHint().height()
                for item, _ in row
            )
        ]
        if not growable:
            return heights
        grown = list(heights)
        total = sum(heights[index] for index in growable) or len(growable)
        spare = surplus
        for index in growable[:-1]:
            share = surplus * heights[index] // total
            grown[index] += share
            spare -= share
        grown[growable[-1]] += spare
        return grown

    @staticmethod
    def _place(item, rect):
        """Put an item at `rect`, which is in the widget's own geometry.

        A widget is positioned directly, because handing a widget-space rect to
        QWidgetItem.setGeometry would have the style's layout-item margins
        added to it a second time.
        """
        widget = item.widget()
        if widget is None:
            item.setGeometry(rect)
        elif not widget.isHidden():
            widget.setGeometry(rect)

    def _row_widths(self, row, used, available):
        """Share a row's slack out by stretch, or claw back an overflow."""
        widths = [self._wanted(item).width() for item, _ in row]
        slack = available - used
        total = sum(stretch for _, stretch in row)
        if slack > 0 and total:
            # Integer division leaves a few pixels over; the last stretchy item
            # absorbs them so the row fills the width exactly.
            spare = slack
            last = None
            for index, (_, stretch) in enumerate(row):
                if not stretch:
                    continue
                share = slack * stretch // total
                widths[index] += share
                spare -= share
                last = index
            widths[last] += spare
        elif slack < 0:
            # The row holds a single item too wide for it: squeeze that item,
            # though its own minimum is a floor, so it may still overhang.
            item = row[0][0]
            widths[0] = max(item.minimumSize().width(), widths[0] + slack)
        return widths


class PlotControlsLayout(FlowLayout):
    """Trace, key controls and event controls above a two-column plot grid.

    Wide: align event controls with the right plot. Narrow: put the trace on
    its own row, keeping key and event controls together on the following row.
    """

    def __init__(self, parent, plot_layout, spacing):
        super().__init__(parent, spacing=spacing)
        self._plot_layout = plot_layout

    def minimumSize(self):
        sizes = [self._wanted(item) for item in self._items]
        if len(sizes) != 3:
            return super().minimumSize()
        return self._with_margins(QSize(
            max(sizes[0].width(), sizes[1].width() + self.spacing() + sizes[2].width()),
            max(size.height() for size in sizes),
        ))

    def _rows(self, available):
        if len(self._items) != 3:
            return super()._rows(available)
        items = list(zip(self._items, self._stretches))
        widths = [self._wanted(item).width() for item in self._items]
        total = sum(widths) + 2 * self.spacing()
        if total <= available:
            return [(items, total)]
        return [(items[:1], widths[0]),
                (items[1:], widths[1] + self.spacing() + widths[2])]

    def _column_widths(self, available):
        trace, tools, events = [self._wanted(item).width() for item in self._items]
        right = min(max(events, (available - self.spacing()) // 3),
                    available - trace - tools - 2 * self.spacing())
        return available - self.spacing() - right, right

    def setGeometry(self, rect):
        if len(self._items) == 3:
            # Stretch factors preserve alignment without imposing a combined
            # minimum width that would prevent the window from reaching a wrap.
            columns = self._column_widths(rect.width()) if len(self._rows(rect.width())) == 1 else (2, 1)
            for index, stretch in enumerate(columns):
                if self._plot_layout.columnStretch(index) != stretch:
                    self._plot_layout.setColumnStretch(index, stretch)
        super().setGeometry(rect)

    def _row_widths(self, row, used, available):
        if len(row) == 3:
            left, right = self._column_widths(available)
            tools = self._wanted(row[1][0]).width()
            return [left - self.spacing() - tools, tools, right]
        return super()._row_widths(row, used, available)
