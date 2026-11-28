"""Shared pytest fixtures."""

import os
import shutil
import sys
from pathlib import Path

import pytest

# Make the Spark job modules importable as plain modules in tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spark" / "jobs"))


@pytest.fixture(scope="session")
def spark():
    """One local SparkSession for all Spark tests (starting the JVM is slow).

    Spark runs on the JVM. Skip (not fail) on machines without Java,
    e.g. Windows dev laptops; CI and Docker both have Java.
    """
    pytest.importorskip("pyspark")
    if not shutil.which("java") and not os.environ.get("JAVA_HOME"):
        pytest.skip("Java not found: Spark tests run in CI and Docker")

    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[1]")
        .appName("parking-pulse-tests")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
        .getOrCreate()
    )
    yield session
    session.stop()
