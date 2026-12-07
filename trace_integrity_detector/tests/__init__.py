"""Tests package for trace integrity detector."""

from .test_cases import get_test_cases, TestCase
from .test_runner import TestRunner, run_tests, TestResult

__all__ = [
    "get_test_cases",
    "TestCase",
    "TestRunner",
    "run_tests",
    "TestResult",
]
