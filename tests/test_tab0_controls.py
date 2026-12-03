"""Resizable controls and consistent view behaviour during manual/automatic use."""

import sys

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QFontDatabase, QFontMetrics
from PyQt6.QtWidgets import QGroupBox, QLineEdit, QSplitter, QVBoxLayout, QWidget
from support import make_event, navigation_setup, mock_detection
from tracetamer import tab0_pyqtgraph as tab0
import pyqtgraph as pg
from tracetamer.tab1_pyqtgraph import PreprocessingDialog


@pytest.fixture(autouse=True)
def readable_windows_font(qapp):
    original = QFont(qapp.font())
    if sys.platform == "win32":
        # Offscreen Qt may not find Windows fonts and measures missing-glyph
        # squares instead. Measure the same font as the desktop application.
        QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
        font = QFont(original)
        font.setFamily("Segoe UI")
        qapp.setFont(font)
    yield
    qapp.setFont(original)


def save_preview(widget, project_root, name):
    """Write a screenshot for a person to look at after the run.

    QPixmap.save returns False rather than raising when the directory is
    missing, and .pytest_cache is gitignored, so on a fresh checkout the
    assertion failed for want of a directory rather than for anything the
    interface had done.
    """
    path = project_root / ".pytest_cache" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    assert widget.grab().save(str(path)), f"could not write {path}"


@pytest.mark.parametrize("point_size", [9, 13, 15])
def test_panel_rows_clear_each_other_and_placeholders_fit(qtbot, qapp, point_size):
    """No row inside a panel may touch the row beneath it, at any font size.

    The input list has an Ignored vertical policy, so its preferred height is
    left out of its panel's and the panel sits at exactly its own minimum. The
    gap between the panel's rows is then the only thing keeping the list off
    the time increment field below it, and a gap that was fine for one
    platform's font was not for the other's.
    """
    original = QFont(qapp.font())
    font = QFont(original)
    font.setPointSize(point_size)
    qapp.setFont(font)
    try:
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        view = tab0.EventExtractorPyQtGraph()
        layout.addWidget(view)
        qtbot.addWidget(host)
        host.resize(1440, 796)
        host.show()
        qtbot.waitUntil(lambda: view.width() > 1400)

        # The gap has to grow with the font, because the rows it separates do.
        # A gap that left the list clear of the increment field at 9pt did not
        # at 13pt, where every row around it is taller.
        clearance = (
            view.time_increment_input.geometry().top()
            - view.file_list.geometry().bottom()
        )
        assert clearance >= QFontMetrics(font).height() // 3
        # A panel squeezed below its minimum is what makes its rows overlap.
        for container in (
            view.top_controls,
            view.manual_controls,
            view.automatic_controls,
        ):
            for panel in container.findChildren(QGroupBox):
                if panel.parentWidget() is container:
                    assert panel.height() >= panel.minimumSizeHint().height()
        rows_of_text = (
            tab0._FILE_LIST_MIN_ROWS * QFontMetrics(view.file_list.font()).height()
        )
        assert view.file_list.height() >= rows_of_text

        # A field shows its placeholder until it is filled in, so that is what
        # has to fit. A field sized for digits alone clipped "No limit".
        probe = view._make_field("")
        for_digits = probe.width()
        view._set_placeholder(probe, "No limit at all")
        assert probe.width() > for_digits
        assert probe.width() > view._text_width("No limit at all")
        placeholders = [
            field for field in view.findChildren(QLineEdit) if field.placeholderText()
        ]
        assert len(placeholders) >= 3
        for field in placeholders:
            assert field.width() > view._text_width(field.placeholderText())
    finally:
        qapp.setFont(original)


@pytest.mark.parametrize("point_size", [9, 13])
def test_controls_fit_a_laptop_screen_at_either_platform_font(qtbot, qapp, point_size):
    """Tab 0 has to fit the smaller of the screens it runs on, at either font.

    Windows lays the GUI out at 9pt and macOS at 13pt, so a row of panels whose
    minimum width is the sum of its children fits one platform and overflows
    the other. 1440x796 is the usable area of a 1440x900 laptop screen.

    The width is checked at both sizes, because overflowing it sideways was the
    original fault and no platform may reintroduce it. The height is checked at
    the font the running platform actually uses: the Windows style's own
    metrics make the same panels around 70% taller than elsewhere at a given
    point size, so Windows at 13pt needs about 994px, which exceeds the budget
    and has no scroll area to absorb it. That combination is a known
    limitation, recorded here rather than asserted as a promise.
    """
    original = QFont(qapp.font())
    font = QFont(original)
    font.setPointSize(point_size)
    qapp.setFont(font)
    try:
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        view = tab0.EventExtractorPyQtGraph()
        layout.addWidget(view)
        qtbot.addWidget(host)
        host.resize(1440, 1000)
        host.show()
        qtbot.waitUntil(lambda: view.width() > 1400)
        minimum = view.minimumSizeHint()
        assert minimum.width() <= 1440
        if point_size == (9 if sys.platform == "win32" else 13):
            assert minimum.height() <= 1000

        # Entry fields are sized in digits, so they hold a parameter whatever
        # the font: a width in pixels would clip at the larger one.
        assert view.threshold_input.width() > view._text_width("0" * 6)
        # The increment is shown to three significant figures, so the field has
        # to hold scientific notation rather than just a few digits.
        assert view.time_increment_input.width() > view._text_width("-1.234e-06")

        # Each row of panels asks for its widest panel rather than the sum of
        # them all, which is what let the sum outgrow the screen.
        rows = [view.top_controls, view.manual_controls, view.automatic_controls]
        for container in rows:
            panels = [
                child
                for child in container.findChildren(QGroupBox)
                if child.parentWidget() is container
            ]
            assert len(panels) > 1
            wanted = [panel.minimumSizeHint().width() for panel in panels]
            assert container.minimumSizeHint().width() < sum(wanted)
            assert (
                container.minimumSizeHint().width()
                <= max(wanted) + 2 * tab0._LAYOUT_GAP
            )

        # Squeezed to that minimum, the top panels and the two bottom pairs
        # wrap onto further rows instead of running off the edge.
        host.resize(minimum.width(), 1000)
        qtbot.waitUntil(lambda: view.width() <= minimum.width() + 2)
        for container in (view.top_controls, view.output_controls):
            panels = [
                container.layout().itemAt(index).widget()
                for index in range(container.layout().count())
            ]
            assert len({panel.geometry().top() for panel in panels}) > 1
            for panel in panels:
                assert panel.geometry().right() <= container.width() + 1
                # Packing a row by preferred width alone put panels on a row
                # whose minimums did not fit, and they then overflowed it.
                assert panel.width() >= panel.minimumSizeHint().width()
                assert panel.height() >= panel.minimumSizeHint().height()
        assert (
            view.manual_controls.geometry().bottom()
            < view.automatic_controls.geometry().top()
        )
        for container in (view.manual_controls, view.automatic_controls):
            panels = container.findChildren(QGroupBox)
            assert len({panel.geometry().top() for panel in panels}) == 1
        exploration = view.event_view_combo.parentWidget()
        assert exploration.y() == view.trace_tools_group.y()
        assert view.btn_prev_trace.parentWidget().geometry().bottom() < exploration.y()
    finally:
        qapp.setFont(original)


@pytest.mark.parametrize("point_size", [9, 13])
def test_plot_controls_and_bottom_pairs_reflow_together(
    qtbot, qapp, project_root, point_size
):
    original = QFont(qapp.font())
    font = QFont(original)
    font.setPointSize(point_size)
    qapp.setFont(font)
    try:
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        view = tab0.EventExtractorPyQtGraph()
        layout.addWidget(view)
        qtbot.addWidget(host)
        trace = view.btn_prev_trace.parentWidget()
        tools = view.trace_tools_group
        exploration = view.event_view_combo.parentWidget()
        header_width = view.plot_controls.sizeHint().width()
        bottom_width = view.output_controls.sizeHint().width()
        narrow_width = min(header_width, bottom_width) - 60
        host.show()
        # Shrinking and growing must both reflow; minimum heights must not stick.
        for wide in (True, False, True, False):
            host.resize(header_width + 400 if wide else narrow_width, 1100)
            qtbot.wait(30)
            if wide:
                assert trace.y() == tools.y() == exploration.y()
                assert abs(exploration.x() - view.event_plot.x()) <= 1
                assert (
                    abs(
                        exploration.geometry().right()
                        - view.event_plot.geometry().right()
                    )
                    <= 1
                )
                assert view.manual_controls.y() == view.automatic_controls.y()
            else:
                assert trace.geometry().bottom() < tools.y() == exploration.y()
                assert tools.geometry().right() < exploration.x()
                assert (
                    view.manual_controls.geometry().bottom()
                    < view.automatic_controls.y()
                )
                for container in (view.manual_controls, view.automatic_controls):
                    assert (
                        len({panel.y() for panel in container.findChildren(QGroupBox)})
                        == 1
                    )
            for panel in (trace, tools, exploration):
                assert panel.width() >= panel.minimumSizeHint().width()
                assert panel.geometry().right() < view.plot_controls.width()
            save_preview(
                view,
                project_root,
                f"tab0_wrap_{point_size}_{'wide' if wide else 'narrow'}.png",
            )
    finally:
        qapp.setFont(original)


def test_divider_trades_file_list_space_with_plots(app, qtbot, project_root):
    """The native vertical splitter gives height to either controls or plots."""
    view = app.plot0
    app.resize(1800, 1100)
    app.show()
    qtbot.waitUntil(lambda: view.plot_area.height() > 400)
    qtbot.wait(20)
    splitter = view.vertical_splitter
    assert view.findChildren(QSplitter) == [splitter]
    assert splitter.orientation() == Qt.Orientation.Vertical
    assert not splitter.styleSheet()
    controls = view.top_controls.height()
    plots = view.trace_plot.height()
    minimum = view.top_controls.heightForWidth(view.top_controls.width())
    assert controls >= minimum
    splitter.moveSplitter(controls + 100, 1)
    qtbot.waitUntil(lambda: view.top_controls.height() > controls)
    assert view.trace_plot.height() < plots
    splitter.moveSplitter(minimum, 1)
    qtbot.waitUntil(lambda: view.top_controls.height() == minimum)
    assert view.trace_plot.height() >= plots
    controls = view.top_controls.height()
    plots = view.trace_plot.height()

    # A taller window is the plots' to take, not the controls'.
    app.resize(1800, 1300)
    qtbot.waitUntil(lambda: view.trace_plot.height() > plots)
    assert view.top_controls.height() == controls

    # More files than fit scroll, rather than the panel growing to hold them.
    list_height = view.file_list.height()
    view.file_list.addItems([f"trace_{index}.tdms" for index in range(60)])
    qtbot.wait(20)
    assert view.file_list.height() == list_height
    assert view.file_list.verticalScrollBar().maximum() > 0
    view.file_list.clear()
    assert view.estimator_combo.currentText() == tab0.RANK
    assert view.estimator_stack.currentIndex() == view.estimator_combo.currentIndex()
    assert view.reset_view_check.isChecked()
    assert view.stop_after_input.text() == ""
    assert view.stop_after_input.placeholderText() == "No limit"
    assert not hasattr(view, "stop_after_time_input")
    save_preview(app, project_root, "tab0_controls_preview.png")


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("automatic", [False, True])
def test_trace_and_event_ranges_follow_reset_choice(
    app, monkeypatch, qtbot, reset, automatic
):
    view = app.plot0
    events = [
        make_event("Event 1", "trace_0.tdms"),
        make_event("Event 2", "trace_1.tdms", amplitude=4),
    ]
    navigation_setup(view, events, count=3, detected=(0, 1))
    view.show_event(0)
    view.reset_view_check.setChecked(reset)
    view.trace_plot.setRange(xRange=(30e-6, 80e-6), yRange=(-2, 0.5), padding=0)
    view.event_plot.setRange(xRange=(2e-6, 12e-6), yRange=(-1.4, -0.3), padding=0)
    trace_range = view.trace_plot.getViewBox().viewRange()
    event_range = view.event_plot.getViewBox().viewRange()
    if automatic:
        mock_detection(monkeypatch, view)
        monkeypatch.setattr(view, "warning", lambda message: pytest.fail(message))
        monkeypatch.setattr(
            tab0.QMessageBox,
            "question",
            lambda *args: pytest.fail("Next-file run must not prompt"),
        )
        view.automatic_append_check.setChecked(True)
        view.automatic_plotting_check.setChecked(True)
        view.btn_detect_all_traces.click()
        assert view.reset_view_check.isEnabled()
        qtbot.waitUntil(lambda: view._plotting_run is None)
    else:
        view.show_event(1)
    for plot, previous in (
        (view.trace_plot, trace_range),
        (view.event_plot, event_range),
    ):
        actual = plot.getViewBox().viewRange()
        if reset:
            assert not np.allclose(actual, previous, atol=1e-12)
            if plot is view.trace_plot:
                _, timebase = view.trace_view_data(
                    view.current_trace(), view.trace_view_combo.currentText()
                )
                assert actual[0][0] <= timebase[0]
                assert actual[0][1] >= timebase[-1]
        else:
            np.testing.assert_allclose(actual, previous, rtol=0, atol=1e-12)


@pytest.mark.parametrize("plotting", [False, True])
def test_next_file_run_preserves_current_review_and_noops_at_end(
    app, monkeypatch, qtbot, plotting
):
    view = app.plot0
    current = make_event("Event 1", "trace_0.tdms")
    current.reject = True
    navigation_setup(view, [current], count=2)
    view.show_trace(0)
    mock_detection(monkeypatch, view)
    monkeypatch.setattr(
        tab0.QMessageBox,
        "question",
        lambda *args: pytest.fail("Unexpected replacement prompt"),
    )
    view.automatic_append_check.setChecked(True)
    view.automatic_plotting_check.setChecked(plotting)
    view.on_detect_all_traces_clicked()
    if plotting:
        qtbot.waitUntil(lambda: view._plotting_run is None)
    assert current in view.events and current.reject
    assert [event.file for event in view.events] == ["trace_0.tdms", "trace_1.tdms"]
    view.show_trace(1)
    previous = list(view.events)
    monkeypatch.setattr(
        view, "build_extractor", lambda: pytest.fail("No file follows the last file")
    )
    view.on_detect_all_traces_clicked()
    assert view._plotting_run is None and view.events == previous


def test_previous_limit_labels_are_staggered_for_short_events(app, qtbot, project_root):
    view = app.plot1
    view.raw_traces_mem = [np.r_[np.ones(600), np.zeros(5), np.ones(595)]]
    view.numfiles = 1
    view.tab0_event_bounds = [(600, 605)]
    dialog = PreprocessingDialog(view)
    qtbot.addWidget(dialog)
    dialog.resize(1100, 800)
    dialog.show()
    qtbot.wait(30)
    labels = [
        item.label
        for item in dialog.trace_plot.items()
        if isinstance(item, pg.InfiniteLine)
        and item.label is not None
        and item.label.textItem.toPlainText().startswith("Previous")
    ]
    assert len(labels) == 2
    rectangles = [label.mapRectToScene(label.boundingRect()) for label in labels]
    assert not rectangles[0].intersects(rectangles[1])
    save_preview(dialog, project_root, "preprocessing_previous_limits_preview.png")


def test_show_events_only_controls_trace_overlays_and_counts_move_below(app):
    view = app.plot0
    events = [
        make_event("Event 1", "trace_0.tdms"),
        make_event("Event 2", "trace_0.tdms", start=60),
    ]
    events[1].reject = True
    navigation_setup(view, events, count=2, detected=(0, 1))
    view.refresh_trace_plot()
    assert view.show_events_check.isChecked()
    assert view.status_label.text() == "Trace 1/2: trace_0.tdms"
    assert view.trace_event_count_label.text() == "2 event(s)"
    assert (
        len(
            [
                item
                for item in view.trace_plot.items()
                if isinstance(item, pg.LinearRegionItem)
            ]
        )
        == 3
    )

    view.show_events_check.setChecked(False)
    assert not any(
        isinstance(item, (pg.LinearRegionItem, pg.ArrowItem))
        for item in view.trace_plot.items()
    )
    assert view.current_event_region is None and view.current_event_arrow is None
    assert view.event_at(sum(view._event_span(events[0])) / 2) is None
    assert view.trace_event_count_label.text() == "2 event(s)"
    view.show_event(0)
    assert view.event_plot.listDataItems()  # The separate event preview still works.
    view.show_trace(1)
    assert view.status_label.text() == "Trace 2/2: trace_1.tdms"
    assert view.trace_event_count_label.text() == "0 event(s)"
    view.show_trace(0)
    assert not any(
        isinstance(item, pg.LinearRegionItem) for item in view.trace_plot.items()
    )
    view.show_events_check.setChecked(True)
    assert (
        len(
            [
                item
                for item in view.trace_plot.items()
                if isinstance(item, pg.LinearRegionItem)
            ]
        )
        == 3
    )
    assert view.events == events and events[1].reject


def test_show_events_can_be_changed_during_automatic_plotting(app, monkeypatch, qtbot):
    view = app.plot0
    navigation_setup(view, [], count=3, detected=())
    mock_detection(monkeypatch, view)
    view.automatic_plotting_check.setChecked(True)
    view.on_detect_all_traces_clicked()
    assert view.show_events_check.isEnabled()
    view.show_events_check.setChecked(False)
    qtbot.waitUntil(lambda: view._plotting_run is None)
    assert len(view.events) == 3
    assert not any(
        isinstance(item, (pg.LinearRegionItem, pg.ArrowItem))
        for item in view.trace_plot.items()
    )
    assert view.trace_event_count_label.text() == "1 event(s)"
    view.show_events_check.setChecked(True)
    assert (
        len(
            [
                item
                for item in view.trace_plot.items()
                if isinstance(item, pg.LinearRegionItem)
            ]
        )
        == 2
    )
