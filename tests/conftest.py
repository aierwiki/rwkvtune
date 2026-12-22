"""Shared by all tests."""
import os

import pytest


@pytest.fixture(autouse=True)
def the_environment_of_every_test():
    """A trainer sets variables of its process (RWKV_DEVICE, RWKV_CTXLEN and others). They end with the test."""
    before = dict(os.environ)
    yield
    for name in os.environ.keys() - before.keys():
        del os.environ[name]
    os.environ.update(before)
