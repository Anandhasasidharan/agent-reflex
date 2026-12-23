
from agent_reflex.storage.models import (
    GraphEdgeRecord,
    RecoveryLogRecord,
    ReliabilityRecord,
    SessionRecord,
    TraceStepRecord,
)


def test_model_tables_exist():
    assert hasattr(SessionRecord, "__tablename__")
    assert SessionRecord.__tablename__ == "sessions"
    assert TraceStepRecord.__tablename__ == "trace_steps"
    assert GraphEdgeRecord.__tablename__ == "graph_edges"
    assert RecoveryLogRecord.__tablename__ == "recovery_logs"
    assert ReliabilityRecord.__tablename__ == "reliability_scores"


def test_session_record_columns():
    cols = [c.name for c in SessionRecord.__table__.columns]
    assert "session_id" in cols
    assert "agent_id" in cols
    assert "failure_type" in cols
    assert "cause_node_id" in cols
    assert "causal_responsibility_score" in cols
    assert "task_description" in cols


def test_trace_step_record_columns():
    cols = [c.name for c in TraceStepRecord.__table__.columns]
    assert "node_id" in cols
    assert "observation" in cols
    assert "thought" in cols
    assert "action" in cols
    assert "result" in cols
    assert "error_flag" in cols


def test_recovery_log_record_columns():
    cols = [c.name for c in RecoveryLogRecord.__table__.columns]
    assert "playbook_name" in cols
    assert "selector" in cols
    assert "success" in cols
    assert "partial" in cols


def test_reliability_record_columns():
    cols = [c.name for c in ReliabilityRecord.__table__.columns]
    assert "agent_id" in cols
    assert "score" in cols
    assert "session_id" in cols


def test_graph_edge_record_columns():
    cols = [c.name for c in GraphEdgeRecord.__table__.columns]
    assert "source_id" in cols
    assert "target_id" in cols
    assert "edge_type" in cols


def test_dashboard_stats_heatmap_endpoint():
    from fastapi.testclient import TestClient

    from agent_reflex.dashboard.api import app
    client = TestClient(app)
    response = client.get("/stats/heatmap", headers={"x-api-key": "test-key"})
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_dashboard_stats_recovery_breakdown_endpoint():
    from fastapi.testclient import TestClient

    from agent_reflex.dashboard.api import app
    client = TestClient(app)
    response = client.get("/stats/recovery-breakdown", headers={"x-api-key": "test-key"})
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_plain_postgresql_url_uses_installed_psycopg2_driver():
    from agent_reflex.common.config import Settings
    from agent_reflex.storage.repository import PostgresRepository

    repository = PostgresRepository(Settings(db_url="postgresql://reflex:unused@localhost:5432/reflex"))
    try:
        assert repository._engine.url.drivername == "postgresql+psycopg2"
    finally:
        repository._engine.dispose()


def test_explicit_sqlite_driver_is_preserved():
    from agent_reflex.common.config import Settings
    from agent_reflex.storage.repository import PostgresRepository

    repository = PostgresRepository(Settings(db_url="sqlite+pysqlite:///:memory:"))
    try:
        assert repository._engine.url.drivername == "sqlite+pysqlite"
    finally:
        repository._engine.dispose()


def test_repository_aggregate_queries_and_date_filters():
    from datetime import datetime

    from agent_reflex.common.config import Settings
    from agent_reflex.storage.repository import PostgresRepository

    repository = PostgresRepository(Settings(db_url="sqlite+pysqlite:///:memory:"))
    try:
        repository.init_db()
        with repository._session() as db:
            db.add_all([
                SessionRecord(session_id="s1", agent_id="test", failure_type="infra_timeout",
                              created_at=datetime(2026, 1, 1)),
                SessionRecord(session_id="s2", agent_id="test", failure_type="infra_timeout",
                              created_at=datetime(2026, 1, 2)),
                SessionRecord(session_id="s3", agent_id="test", failure_type=None,
                              created_at=datetime(2026, 1, 3)),
                RecoveryLogRecord(session_id="s1", playbook_name="retry", selector="adaptive", success=1),
                RecoveryLogRecord(session_id="s2", playbook_name="retry", selector="adaptive", success=0),
            ])
            db.commit()
        assert repository.get_failure_type_counts() == {"infra_timeout": 2}
        assert repository.get_recovery_breakdown() == [{
            "playbook": "retry", "selector": "adaptive", "total": 2,
            "successes": 1, "success_rate": 0.5,
        }]
        items, total = repository.list_sessions(since=datetime(2026, 1, 2), until=datetime(2026, 1, 2))
        assert total == 1
        assert [item["session_id"] for item in items] == ["s2"]
    finally:
        repository._engine.dispose()
