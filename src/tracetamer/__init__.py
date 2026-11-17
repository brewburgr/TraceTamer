"""TraceTamer: extract and analyse events from solid-state nanopore current traces.

The analysis layer is in :mod:`tracetamer.extractor_utils` and depends only on
numpy, scipy and nptdms, so it can be used without starting the interface::

    from tracetamer.extractor_utils.traces import traces_manager_from_filelist
    from tracetamer.extractor_utils.event_detection import EventExtractor

The interface is started with the ``tracetamer`` command, or with
``python -m tracetamer``.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
