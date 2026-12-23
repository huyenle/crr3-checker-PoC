"""Shared fixtures: regenerate the portfolio and ground truth once per session so
tests always run against artifacts produced by the current code."""

from __future__ import annotations

import importlib
import warnings

import pytest
