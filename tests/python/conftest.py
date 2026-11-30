"""Test setup. With QMC_BUILD=<CMake build folder> (as `make test` sets it) the tests use that build's compiled module
and programs; without it they use the installed package (pip install .) and the qmc-* programs it put on PATH."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILD = os.environ.get("QMC_BUILD")
if BUILD is None and os.path.isdir(os.path.join(ROOT, "build", "dev", "python", "qmc_suite")):
    BUILD = os.path.join(ROOT, "build", "dev")
if BUILD:
    os.environ["QMC_BUILD"] = BUILD
    os.environ.setdefault("QMC_CORE_DIR", os.path.join(BUILD, "python", "qmc_suite"))
    sys.path.insert(0, os.path.join(ROOT, "python"))
DATA = os.path.join(ROOT, "tests", "data")

from qmc_suite.api import find_program  # noqa: E402


@pytest.fixture(scope="session")
def qmc_ice():
    return find_program("qmc-ice")


@pytest.fixture(scope="session")
def qmc_tfim():
    return find_program("qmc-tfim")


@pytest.fixture(scope="session")
def qmc_sse():
    return find_program("qmc-sse")


@pytest.fixture(scope="session")
def qmc_worm():
    return find_program("qmc-worm")
