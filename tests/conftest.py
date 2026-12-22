"""Shared by all tests."""
import os

import pytest


@pytest.fixture(autouse=True)
def the_environment_of_every_test():
    """A trainer sets variables of its process: ``RWKV_DEVICE=cpu``, say, which sends the WKV of every later model to the
    CPU operator. They end with the test."""
    before = dict(os.environ)
    yield
    for name in os.environ.keys() - before.keys():
        del os.environ[name]
    os.environ.update(before)
