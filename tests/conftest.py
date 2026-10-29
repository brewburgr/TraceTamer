import hashlib
import os
import sys
from pathlib import Path

import pytest


TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
TESTDATA_DIR = TESTS_DIR / "testdata"

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import App


def _file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="session", autouse=True)
def preserve_checked_in_testdata():
    protected = sorted(TESTDATA_DIR.glob("*"))
    original_digests = {
        path: _file_digest(path) for path in protected if path.is_file()
    }
    yield
    assert {
        path: _file_digest(path) for path in original_digests
    } == original_digests, "A test modified a checked-in testdata fixture"


@pytest.fixture
def project_root():
    return PROJECT_ROOT


@pytest.fixture
def testdata_dir():
    return TESTDATA_DIR


@pytest.fixture
def legacy_hdf_path(testdata_dir):
    return testdata_dir / "Analysis_26Mar25.h5"


@pytest.fixture
def app(qtbot):
    window = App()
    window.closeEvent = lambda event: event.accept()
    qtbot.addWidget(window)
    return window
