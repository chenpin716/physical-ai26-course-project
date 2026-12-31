"""Unit tests for the Advanced Level LongHorizonSubtaskAxis verifier extension."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data_verification.query import query
from data_verification.store import ingest_dataset
from data_verification.verify import verify_store


def _write_synthetic_subtask_dataset(root: Path, *, low_stack3: bool = False) -> Path:
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)

    info = {
        "codebase_version": "v3.0",
        "robot_type": "franka_panda",
        "total_episodes": 2,
        "total_frames": 20,
        "total_tasks": 5,
        "fps": 30,
        "features": {
            "action": {"dtype": "float32", "shape": [8]},
            "observation.state": {"dtype": "float32", "shape": [14]},
            "subtask.phase": {"dtype": "int64", "shape": [1]},
            "subtask.valid": {"dtype": "int64", "shape": [1]},
            "subtask.level": {"dtype": "int64", "shape": [1]},
            "subtask.recovery": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))

    tasks = pa.table(
        {
            "task_index": [0, 1, 2, 3, 4],
            "__index_level_0__": [
                "Place the bowl.",
                "Pick the bowl.",
                "Place the cup.",
                "Pick the cup.",
                "Stack the bowl.",
            ],
        }
    )
    pq.write_table(tasks, root / "meta" / "tasks.parquet")

    rows = []
    for ep in range(2):
        for fr in range(10):
            tid = fr % 5
            lvl = (fr % 4) if not (low_stack3 and (fr % 4) == 3) else 0
            ph = 1 if (fr % 2 == 0) else 4
            rec = 1 if fr >= 7 else 0
            rows.append((ep, fr, tid, [ph], [10], [lvl], [rec]))

    table = pa.table(
        {
            "episode_index": [r[0] for r in rows],
            "frame_index": [r[1] for r in rows],
            "task_index": [r[2] for r in rows],
            "subtask.phase": [r[3] for r in rows],
            "subtask.valid": [r[4] for r in rows],
            "subtask.level": [r[5] for r in rows],
            "subtask.recovery": [r[6] for r in rows],
        }
    )
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")
    return root


def _write_spec(path: Path) -> Path:
    path.write_text(
        """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/test#> .

spec:axis a cp:LongHorizonSubtaskAxis ;
    cp:hasRequirement spec:r_pick_bowl , spec:r_level3 , spec:r_recovery .

spec:r_pick_bowl a cp:AtomicTaskCoverageRequirement ;
    cp:taskText "Pick the bowl." ;
    cp:minEpisodes 2 ;
    cp:minScoredFrames 4 .

spec:r_level3 a cp:StackLevelCoverageRequirement ;
    cp:stackLevel 3 ;
    cp:minEpisodes 2 ;
    cp:minScoredFrames 4 .

spec:r_recovery a cp:RecoveryCoverageRequirement ;
    cp:minRecoveryEpisodes 2 ;
    cp:minRecoveryFrames 6 ;
    cp:minCriticalPhaseFrames 8 .
"""
    )
    return path


def test_long_horizon_subtask_passes_and_queries(tmp_path: Path) -> None:
    ds = _write_synthetic_subtask_dataset(tmp_path / "ds_ok")
    spec = _write_spec(tmp_path / "spec.ttl")
    store, _ = ingest_dataset(ds, stores=tmp_path / "stores", name="ds_ok")
    res = verify_store(store, [spec])
    assert res.passed, res.checks[0].violations + res.checks[0].errors
    assert len(res.checks) == 1
    assert len(res.checks[0].axes) == 1
    assert len(res.checks[0].axes[0].tables()) == 3

    query_path = Path(__file__).resolve().parents[1] / "queries" / "subtask_coverage.rq"
    q_json = json.loads(query(store, query_path.read_text(), fmt="json"))
    assert len(q_json) == 3
    assert all(str(row["met"]).lower() == "true" for row in q_json)


def test_long_horizon_subtask_detects_missing_stack_level(tmp_path: Path) -> None:
    ds = _write_synthetic_subtask_dataset(tmp_path / "ds_low", low_stack3=True)
    spec = _write_spec(tmp_path / "spec.ttl")
    store, _ = ingest_dataset(ds, stores=tmp_path / "stores", name="ds_low")
    res = verify_store(store, [spec])
    assert not res.passed
    assert any("Stack level 3" in f.message for f in res.checks[0].violations)
