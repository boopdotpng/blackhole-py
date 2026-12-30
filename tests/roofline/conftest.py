"""Shared hardware session fixtures for Blackhole silicon roofline tests."""
from __future__ import annotations

import pytest

from tinybh.runtime import Cluster, get_cluster
from tinybh.runtime.card import visible_cards
from .harness import HAVE_DEVICE


@pytest.fixture(scope="session")
def card():
  if not HAVE_DEVICE: pytest.skip("requires a locked Blackhole card")
  return Cluster([0], eth=False)[0]


@pytest.fixture(scope="session")
def cluster():
  if not HAVE_DEVICE: pytest.skip("requires locked Blackhole cards")
  if len(visible_cards()) < 2: pytest.skip("requires >=2 visible Blackhole cards (unset TT_DEVICES to test both)")
  return get_cluster()
