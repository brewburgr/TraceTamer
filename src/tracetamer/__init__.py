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

"""TraceTamer: extract and analyse events from solid-state nanopore current traces.

The analysis layer is in :mod:`tracetamer.extractor_utils` and depends only on
numpy, scipy and nptdms, so it can be used without starting the interface::

    from tracetamer.extractor_utils.traces import traces_manager_from_filelist
    from tracetamer.extractor_utils.event_detection import EventExtractor

The interface is started with the ``tracetamer`` command, or with
``python -m tracetamer``.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
