"""The wrapping layout the Tab 0 control rows are built on."""

import pytest
from PyQt6.QtWidgets import QGroupBox, QLabel, QSizePolicy, QVBoxLayout, QWidget

from tracetamer.flow_layout import FlowLayout

SPACING = 6


def build(qtbot, widths, stretches=None, height=40):
    """A host whose flow layout holds one fixed-width label per entry."""
    host = QWidget()
    flow = FlowLayout(host, spacing=SPACING)
    labels = []
    for index, width in enumerate(widths):
        label = QLabel(f"box{index}")
        label.setFixedWidth(width)
        label.setMinimumHeight(height)
        flow.add(label, 0 if stretches is None else stretches[index])
        labels.append(label)
    qtbot.addWidget(host)
    return host, flow, labels


def rows_of(labels):
    """The labels grouped by the row they ended up on, top row first."""
    rows = {}
    for label in labels:
        rows.setdefault(label.y(), []).append(label)
    return [rows[y] for y in sorted(rows)]


def test_minimum_width_is_the_widest_child_not_the_sum(qtbot):
    """The whole point: a row must not demand the sum of its children.

    A QHBoxLayout does, which is what made the Tab 0 control rows wider than
    a laptop screen once the platform font grew.
    """
    host, flow, _ = build(qtbot, [400, 300, 300, 200])
    assert flow.minimumSize().width() == 400
    assert flow.minimumSize().width() < 400 + 300 + 300 + 200


def test_everything_sits_on_one_row_when_the_width_allows(qtbot):
    host, flow, labels = build(qtbot, [400, 300, 300, 200])
    host.resize(1400, 300)
    flow.setGeometry(host.rect())
    assert len(rows_of(labels)) == 1


@pytest.mark.parametrize("width,expected_rows", [(900, 2), (700, 3), (400, 4)])
def test_rows_wrap_as_the_width_runs_short(qtbot, width, expected_rows):
    host, flow, labels = build(qtbot, [400, 300, 300, 200])
    host.resize(width, 400)
    flow.setGeometry(host.rect())
    assert len(rows_of(labels)) == expected_rows
    for label in labels:
        assert label.geometry().right() <= max(width, label.width())


def test_row_slack_is_shared_out_by_stretch(qtbot):
    """A row that does fit on one line should look as QHBoxLayout left it."""
    host = QWidget()
    flow = FlowLayout(host, spacing=SPACING)
    labels = []
    for stretch in (2, 1):
        label = QLabel("x")
        label.setMinimumWidth(100)
        flow.add(label, stretch)
        labels.append(label)
    qtbot.addWidget(host)
    host.resize(1000, 200)
    flow.setGeometry(host.rect())
    wide, narrow = labels
    assert wide.width() + narrow.width() + SPACING == 1000
    # Like QHBoxLayout, it is the space left over once every item has what it
    # asked for that gets split by stretch -- two thirds against one here, to
    # within the rounding of integer pixels.
    assert abs((wide.width() - 100) - 2 * (narrow.width() - 100)) <= 2


def test_an_item_is_never_packed_below_its_own_minimum(qtbot):
    """A widget whose policy discards its preferred size still needs its own.

    An Ignored size policy makes QWidgetItem report a (0, 0) size hint, so a
    layout that trusts the hint packs the item as nothing at all and reports a
    height too small for it. Tab 0's input list is such a widget.
    """
    host = QWidget()
    flow = FlowLayout(host, spacing=SPACING)
    ignored = QLabel("ignored")
    ignored.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
    ignored.setMinimumSize(300, 90)
    ordinary = QLabel("ordinary")
    ordinary.setMinimumSize(250, 40)
    flow.add(ignored)
    flow.add(ordinary)
    qtbot.addWidget(host)
    host.show()
    qtbot.waitExposed(host)

    assert flow.itemAt(0).sizeHint().width() == 0, "precondition: the hint is discarded"
    assert flow.minimumSize().width() == 300
    assert flow.heightForWidth(1000) >= 90
    # Too narrow for both minimums, so they belong on separate rows.
    host.resize(400, 400)
    flow.setGeometry(host.rect())
    assert len(rows_of([ignored, ordinary])) == 2
    assert flow.heightForWidth(400) >= 90 + 40 + SPACING


def test_items_are_measured_in_the_space_a_widget_is_actually_given(qtbot):
    """Measuring in layout-item space shortchanges the widget on macOS.

    A QWidgetItem reports its size hint in "layout item" space, which the
    macOS style declares up to 16px smaller than the widget it stands for, and
    setting the item's geometry does not add that margin back. A layout that
    both measures and places in that space hands every widget less than it
    asked for, and the panel's rows then overlap.

    The delta is zero under the styles available off a Mac, so this asserts
    the invariant rather than the gap: run the suite with
    QT_QPA_PLATFORM=cocoa to exercise it for real.
    """
    host = QWidget()
    flow = FlowLayout(host, spacing=SPACING)
    box = QGroupBox("panel")
    inner = QVBoxLayout(box)
    for index in range(4):
        inner.addWidget(QLabel(f"row {index}"))
    flow.add(box)
    qtbot.addWidget(host)
    host.show()
    qtbot.waitExposed(host)

    wanted = flow._wanted(flow.itemAt(0))
    assert wanted.height() >= box.sizeHint().height()
    assert wanted.height() >= box.minimumSizeHint().height()
    assert wanted.width() >= box.minimumSizeHint().width()

    # And laying it out gives it that, rather than the item-space figure.
    host.resize(600, flow.heightForWidth(600))
    flow.setGeometry(host.rect())
    assert box.height() >= box.minimumSizeHint().height()


def test_surplus_height_goes_to_the_rows_that_can_use_it(qtbot):
    """A container given more height than its rows need shares it out.

    Qt's own layouts stretch their items to the height they are given, so this
    one does too. Nothing in Tab 0 currently hands a row surplus height -- the
    control rows take exactly what they ask for -- but a layout that silently
    left the extra unused would be a trap for whoever did.
    """
    host, flow, labels = build(qtbot, [400, 300], height=40)
    host.resize(1400, 300)
    flow.setGeometry(host.rect())
    assert len(rows_of(labels)) == 1
    # One row, so all of the spare height is its to take.
    assert labels[0].height() == 300

    fixed = QLabel("fixed")
    fixed.setFixedSize(100, 30)
    host2 = QWidget()
    flow2 = FlowLayout(host2, spacing=SPACING)
    flow2.add(fixed)
    qtbot.addWidget(host2)
    host2.resize(1400, 300)
    flow2.setGeometry(host2.rect())
    assert fixed.height() == 30, "a widget that cannot grow is left alone"
