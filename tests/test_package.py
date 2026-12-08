from __future__ import annotations

import importlib.metadata

import dynachron as m


def test_version() -> None:
    assert importlib.metadata.version("dynachron") == m.__version__
