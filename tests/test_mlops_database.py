"""数据库巡检的取样窗口、时间字段绑定与查询错误回归测试。"""

from datetime import datetime, timedelta
import sqlite3

import pytest
from sqlalchemy.exc import SQLAlchemyError

from model_code.database.db_connector import DatabaseConnector


END = datetime(2026, 6, 20, 12)
START = END - timedelta(days=7)


@pytest.fixture()
def source(tmp_path):
    path = tmp_path / "monitor.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE prod (value INTEGER, created_at TEXT)")
        db.executemany("INSERT INTO prod VALUES (?, ?)", [
            (-1, (END - timedelta(days=60)).isoformat()),
        ] * 5000)
        db.executemany("INSERT INTO prod VALUES (?, ?)", [
            (i, (END - timedelta(seconds=i)).isoformat(sep="T" if i % 2 else " "))
            for i in range(150)
        ])
        db.executemany("INSERT INTO prod VALUES (?, ?)", [
            (-2, (END + timedelta(seconds=1)).isoformat()),
            (-3, "invalid"),
            (-4, None),
        ])
    db.close()
    with DatabaseConnector({"db_type": "sqlite", "database": str(path)}) as connector:
        yield connector


def test_monitor_filters_before_limit_and_sorts_mixed_iso_timestamps(source):
    source.validate_monitor_source("main.prod", "created_at")
    args = dict(time_column="created_at", start=START, end=END)
    rows = source.read_monitor_window("main.prod", **args, limit=5000)
    assert rows["value"].tolist() == list(range(150))
    latest = source.read_monitor_window("prod", **args, limit=3)
    assert latest["value"].tolist() == [0, 1, 2]


def test_monitor_includes_both_boundaries_and_quotes_identifiers(source):
    source.execute('CREATE TABLE "order" (value INTEGER, "录入时间" DATETIME)')
    for i, ts in enumerate([START - timedelta(seconds=1), START, END, END + timedelta(seconds=1)]):
        source.execute('INSERT INTO "order" VALUES (:v, :ts)', {"v": i, "ts": ts.isoformat()})
    rows = source.read_monitor_window("order", time_column="录入时间", start=START, end=END, limit=5)
    assert rows["value"].tolist() == [2, 1]


def test_monitor_without_time_column_reads_limited_rows(source):
    source.validate_monitor_source("prod", None)
    args = dict(start=END + timedelta(days=1), end=END + timedelta(days=2), limit=7)
    assert source.read_monitor_window("prod", time_column="created_at", **args).empty
    assert len(source.read_monitor_window("prod", time_column=None, **args)) == 7


@pytest.mark.parametrize("time_column", ["missing", "value", "created_at DESC", "prod.created_at", ""])
def test_monitor_rejects_missing_or_non_time_column(source, time_column):
    with pytest.raises(ValueError, match="时间列"):
        source.validate_monitor_source("prod", time_column)


def test_monitor_rechecks_schema_when_reading(source):
    with pytest.raises(LookupError, match="未找到数据表"):
        source.validate_monitor_source("missing", None)
    with pytest.raises(ValueError):
        source.validate_monitor_source("bad name", None)
    source.validate_monitor_source("prod", "created_at")
    source.execute("ALTER TABLE prod RENAME COLUMN created_at TO changed")
    with pytest.raises(ValueError, match="时间列"):
        source.read_monitor_window("prod", time_column="created_at", start=START, end=END, limit=5)


def test_monitor_propagates_query_failure_instead_of_reporting_empty_window(source):
    # 视图可反射，读取时 SQLite 的整数溢出在 SQL 执行阶段触发。
    source.execute("CREATE VIEW broken AS SELECT abs(-9223372036854775808) AS x")
    source.validate_monitor_source("broken", None)
    with pytest.raises(SQLAlchemyError):
        source.read_monitor_window("broken", time_column=None, start=START, end=END, limit=1)
