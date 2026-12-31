"""Long-Horizon Subtask, Stack-Level & Recovery axis (Advanced Level V1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdflib import RDF, XSD, Graph, Literal, URIRef

from ...graph import CP
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, Verifier
from .coverage import CRITICAL_PHASES, check_long_horizon_subtask

_WHOLE_FIELDS = [
    CP.minEpisodes,
    CP.minScoredFrames,
    CP.stackLevel,
    CP.minRecoveryEpisodes,
    CP.minRecoveryFrames,
    CP.minCriticalPhaseFrames,
]


class LongHorizonSubtaskVerifier(Verifier):
    name = "long_horizon_subtask"
    axis_class = CP.LongHorizonSubtaskAxis
    package = __name__

    def ingest_dataset(self, root: Path, graph: Graph, dataset: URIRef) -> list[str]:
        info_path = root / "meta" / "info.json"
        if not info_path.is_file():
            return []
        features = json.loads(info_path.read_text()).get("features", {})
        needed = ["subtask.phase", "subtask.valid", "subtask.level", "subtask.recovery"]
        if not all(k in features for k in needed):
            return []

        tasks_path = root / "meta" / "tasks.parquet"
        if not tasks_path.is_file():
            return ["Dataset declares subtask.* features but meta/tasks.parquet is missing"]
        tasks = pq.read_table(tasks_path).to_pydict()
        texts = tasks.get("task") or tasks.get("__index_level_0__")
        if "task_index" not in tasks or texts is None:
            return ["meta/tasks.parquet is missing task_index or task text"]
        id2task = {int(i): str(t) for i, t in zip(tasks["task_index"], texts)}

        shards = sorted((root / "data").glob("**/*.parquet"))
        cols = ["episode_index", "task_index", *needed]
        tables = [pq.read_table(s, columns=cols) for s in shards]
        table = pa.concat_tables(tables)

        def _col1d(name: str) -> np.ndarray:
            arr = table[name].to_numpy()
            if arr.dtype == object:
                return np.array([int(x[0]) if hasattr(x, "__len__") else int(x) for x in arr], dtype=np.int64)
            return arr.reshape(-1).astype(np.int64)

        ep_arr = _col1d("episode_index")
        ti_arr = _col1d("task_index")
        ph_arr = _col1d("subtask.phase")
        va_arr = _col1d("subtask.valid")
        lv_arr = _col1d("subtask.level")
        rc_arr = _col1d("subtask.recovery")

        graph.add((dataset, CP.hasSubtaskSchema, Literal(True, datatype=XSD.boolean)))
        crit_mask = np.isin(ph_arr, CRITICAL_PHASES)
        scored_mask = va_arr > 0

        for ep_id in np.unique(ep_arr):
            ep_idx = int(ep_id)
            ep_iri = URIRef(f"{dataset}/episode/{ep_idx}")
            em = (ep_arr == ep_id) & scored_mask
            scored_n = int(em.sum())
            rec_n = int((em & (rc_arr == 1)).sum())
            crit_n = int((em & crit_mask).sum())

            graph.add((ep_iri, CP.scoredFrames, Literal(scored_n, datatype=XSD.nonNegativeInteger)))
            graph.add((ep_iri, CP.recoveryFrames, Literal(rec_n, datatype=XSD.nonNegativeInteger)))
            graph.add((ep_iri, CP.criticalPhaseFrames, Literal(crit_n, datatype=XSD.nonNegativeInteger)))

            # Per-episode atomic task counts
            for tid, t_txt in sorted(id2task.items()):
                cnt = int((em & (ti_arr == tid)).sum())
                if cnt > 0:
                    rec_iri = URIRef(f"{ep_iri}/subtask/{tid}")
                    graph.add((ep_iri, CP.hasSubtaskRecord, rec_iri))
                    graph.add((rec_iri, RDF.type, CP.SubtaskRecord))
                    graph.add((rec_iri, CP.taskText, Literal(t_txt)))
                    graph.add((rec_iri, CP.scoredFrames, Literal(cnt, datatype=XSD.nonNegativeInteger)))

            # Per-episode stack level counts
            for lvl in np.unique(lv_arr[em]):
                lvl_int = int(lvl)
                cnt = int((em & (lv_arr == lvl)).sum())
                if cnt > 0:
                    lvl_iri = URIRef(f"{ep_iri}/level/{lvl_int}")
                    graph.add((ep_iri, CP.hasStackLevelRecord, lvl_iri))
                    graph.add((lvl_iri, RDF.type, CP.StackLevelRecord))
                    graph.add((lvl_iri, CP.stackLevel, Literal(lvl_int, datatype=XSD.nonNegativeInteger)))
                    graph.add((lvl_iri, CP.scoredFrames, Literal(cnt, datatype=XSD.nonNegativeInteger)))

        return []

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.LongHorizonSubtaskAxis)):
            return []
        label_fn = lambda n: str(n).rsplit("#", 1)[-1]
        todo = todo_fields(spec, label_fn)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, [], _WHOLE_FIELDS, label_fn)
        if errors:
            return errors
        for req in spec.subjects(None, CP.AtomicTaskCoverageRequirement):
            for field_p in (CP.minEpisodes, CP.minScoredFrames):
                v = number(spec, req, field_p)
                if v is not None and v < 1:
                    errors.append(f"{req}: {field_p} must be >= 1, got {v:g}")
        for req in spec.subjects(None, CP.StackLevelCoverageRequirement):
            lvl = number(spec, req, CP.stackLevel)
            if lvl is not None and lvl < 0:
                errors.append(f"{req}: stackLevel must be >= 0, got {lvl:g}")
        for req in spec.subjects(None, CP.RecoveryCoverageRequirement):
            for field_p in (CP.minRecoveryEpisodes, CP.minRecoveryFrames, CP.minCriticalPhaseFrames):
                v = number(spec, req, field_p)
                if v is not None and v < 1:
                    errors.append(f"{req}: {field_p} must be >= 1, got {v:g}")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        if not any(graph.objects(dataset, CP.hasSubtaskSchema)):
            return [
                "Dataset has no subtask.* columns (subtask.phase, subtask.valid, subtask.level, subtask.recovery) "
                "required by LongHorizonSubtaskAxis"
            ]
        return []

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_long_horizon_subtask(graph, dataset, self.name)
