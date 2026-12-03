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

"""Stage HDF saves and encode readable settings with legacy dict support."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import tempfile


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value


def encode_settings(settings):
    return json.dumps(_json_value(settings), ensure_ascii=True, allow_nan=False, indent=2)


def decode_settings(value):
    """PyTables already decodes legacy pickled dictionaries on attribute reads."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return {}
    if not isinstance(value, dict):
        return {}

    def restore(item):
        if isinstance(item, dict):
            return {key: restore(val) for key, val in item.items()}
        if isinstance(item, list):
            return [restore(val) for val in item]
        if isinstance(item, str) and item in {"Infinity", "-Infinity", "NaN"}:
            return float(item)
        return item

    return restore(value)


def global_detection_settings(settings):
    """Retain one settings snapshot, never a growing per-recording dictionary."""
    settings = decode_settings(settings)
    sources = settings.pop("sources", None)
    if isinstance(sources, dict) and sources:
        latest = decode_settings(next(reversed(sources.values())))
        latest.update(settings)
        return latest
    return settings


class WorkingHdf:
    """One session copy; the published analysis changes only on explicit save."""

    def __init__(self, destination):
        self.destination = Path(destination).resolve()
        self.signature = self._signature()
        self.uncertain = False
        fd, self.path = tempfile.mkstemp(
            prefix=f".{self.destination.name}.", suffix=".working.h5",
            dir=self.destination.parent,
        )
        os.close(fd)
        try:
            shutil.copyfile(self.destination, self.path)
            if self._signature() != self.signature:
                raise OSError("The analysis changed while its working copy was created.")
        except Exception:
            self.discard()
            raise

    def _signature(self):
        try:
            stat = self.destination.stat()
            return stat.st_mtime_ns, stat.st_size, stat.st_ino
        except FileNotFoundError:
            return None

    def publish(self, destination=None, finish=False):
        target = Path(destination or self.destination).resolve()
        if target == Path(self.path).resolve():
            raise ValueError("Choose an analysis filename, not the working file.")
        if target == self.destination and (
            self.uncertain or self._signature() != self.signature
        ):
            raise OSError("The original changed or an earlier write failed. Save to a separate file.")
        if finish and target.parent == Path(self.path).parent:
            with open(self.path, "rb+") as stream:
                os.fsync(stream.fileno())
            os.replace(self.path, target)
        else:
            with staged_hdf_save(target, source=self.path):
                pass
            if finish:
                self.discard()
        self.destination = target
        self.signature = self._signature()
        self.uncertain = False

    def discard(self):
        Path(self.path).unlink(missing_ok=True)


@contextmanager
def staged_hdf_save(destination, source=None):
    """Yield a sibling working file, then replace the destination on success.

    Copy an existing source to preserve its schema and unrelated analysis data.
    The sibling file keeps replacement on the same filesystem. Any write or
    replacement failure leaves the destination unchanged.
    """
    destination = Path(destination)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp.h5", dir=destination.parent
    )
    os.close(fd)
    try:
        if source is not None:
            shutil.copyfile(source, temporary)
        yield temporary
        with open(temporary, "rb+") as working_file:
            working_file.flush()
            os.fsync(working_file.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            # Replacement already removed the temporary name, or Windows still
            # has a handle open. Never obscure the original save error.
            pass
