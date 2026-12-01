"""Incremental TDMS discovery without opening samples or TDMS metadata."""

import os
import time
from dataclasses import dataclass

from .utils import tdms_writer_closed


@dataclass
class FolderFile:
    signature: tuple[int, int] | None = None
    ready: bool = False
    reason: str = "Awaiting readiness check"


def scan_tdms_folder(folder, files, minimum_age, *, probe=None, now=None):
    """Update readiness in place; return changed sources and unexpected errors.

    Unchanged verified older files are reused. The newest file is always checked,
    as are all pending files. Missing registered files remain registered/pending.
    """
    probe = tdms_writer_closed if probe is None else probe
    now = time.time() if now is None else now
    discovered = {}
    errors = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name.lower().endswith(".tdms") and entry.is_file():
                path = os.path.abspath(entry.path)
                try:
                    stat = entry.stat()
                    discovered[path] = (stat.st_size, stat.st_mtime_ns)
                except OSError as exc:
                    discovered[path] = None
                    errors.append(f"Could not inspect {path}: {exc}")
    newest = max(discovered, key=lambda path: (discovered[path] or (0, 0))[1], default=None)
    changed = set()
    # Case-insensitive path identity on Windows, preserving the registered name.
    registered = {os.path.normcase(os.path.abspath(path)): path for path in files}
    for found_path in sorted(discovered):
        path = registered.get(os.path.normcase(found_path), found_path)
        signature = discovered[found_path]
        state = files.setdefault(path, FolderFile())
        if state.signature is not None and state.signature != signature:
            changed.add(path)
            state.ready = False
        unchanged = state.signature == signature
        state.signature = signature
        if signature is None:
            state.ready, state.reason = False, "Could not inspect file"
            continue
        if state.ready and unchanged and found_path != newest:
            continue
        state.ready = False
        if now - signature[1] / 1e9 < minimum_age:
            state.reason = "Recently modified; waiting for minimum modification age"
            continue
        try:
            if not probe(path):
                state.reason = "Writer open; waiting for file to close"
                continue
            stat = os.stat(path)
            after = (stat.st_size, stat.st_mtime_ns)
            if after != signature:
                changed.add(path)
                state.signature = after
                state.reason = "File changed during readiness check"
                continue
        except (OSError, NotImplementedError) as exc:
            state.reason = f"Readiness probe error: {exc}"
            errors.append(f"Could not verify {path}: {exc}")
            continue
        state.ready, state.reason = True, "Ready"
    present = {os.path.normcase(path) for path in discovered}
    for path, state in files.items():
        if os.path.normcase(os.path.dirname(os.path.abspath(path))) != os.path.normcase(os.path.abspath(folder)):
            continue
        if os.path.normcase(os.path.abspath(path)) not in present:
            if state.signature is not None and not state.reason.startswith("File missing"):
                changed.add(path)
            state.ready, state.reason = False, "File missing; retained in the session"
            errors.append(f"Monitored file is missing: {path}")
    return changed, errors
