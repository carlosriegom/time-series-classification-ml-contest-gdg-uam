"""Shared pytest configuration.

Rule: a test marked ``slow`` is never part of the ``fast`` suite, even when its module sets
``pytestmark = pytest.mark.fast`` (pytest would otherwise give it both markers and ``-m fast``
would still select it, e.g. ``tests/test_v2.py::test_large_minirocket_spec_compiles...``).
"""


def pytest_collection_modifyitems(config, items):
    if "fast" not in (config.getoption("markexpr") or ""):
        return
    slow = [it for it in items if it.get_closest_marker("slow") is not None]
    if slow:
        config.hook.pytest_deselected(items=slow)
        items[:] = [it for it in items if it.get_closest_marker("slow") is None]
