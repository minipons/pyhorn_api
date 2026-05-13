"""Shared pytest fixtures."""
import shutil
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def gdb_tmp_path():
    """Return a temporary Path inside GDB_ROOT that is cleaned up after the test.

    The FastAPI server enforces GDB_ROOT as the allowed directory,
    so test files must live under /Users/guillaume/pyhorn/.
    """
    tmpdir = tempfile.mkdtemp(dir="/Users/guillaume/pyhorn")
    yield Path(tmpdir)
    shutil.rmtree(tmpdir, ignore_errors=True)
