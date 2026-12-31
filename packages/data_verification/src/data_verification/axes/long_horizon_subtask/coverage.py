"""Coverage verification for the Long-Horizon Subtask, Stack-Level & Recovery axis."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from rdflib import XSD, Graph, Literal, URIRef

from ...graph import CP
from ...verifier import AxisCheck, Finding, ReportTable, pct

CRITICAL_PHASES = (1, 2, 5, 6)  # align, close, lower, release

ATOMIC_REQS_QUERY = """
SELECT ?req ?taskText ?minEp ?minFrames WHERE {
    ?dataset cp:hasGeneralizationAxis ?axis .
    ?axis a cp:LongHorizonSubtaskAxis ; cp:hasRequirement ?req .
    ?req a cp:AtomicTaskCoverageRequirement ;
         cp:taskText ?taskText ;
         cp:minEpisodes ?minEp ;
         cp:minScoredFrames ?minFrames .
}
"""

LEVEL_REQS_QUERY = """
SELECT ?req ?level ?minEp ?minFrames WHERE {
    ?dataset cp:hasGeneralizationAxis ?axis .
    ?axis a cp:LongHorizonSubtaskAxis ; cp:hasRequirement ?req .
    ?req a cp:StackLevelCoverageRequirement ;
         cp:stackLevel ?level ;
         cp:minEpisodes ?minEp ;
         cp:minScoredFrames ?minFrames .
}
"""

RECOVERY_REQS_QUERY = """
SELECT ?req ?minRecEp ?minRecFrames ?minCritFrames WHERE {
    ?dataset cp:hasGeneralizationAxis ?axis .
    ?axis a cp:LongHorizonSubtaskAxis ; cp:hasRequirement ?req .
    ?req a cp:RecoveryCoverageRequirement ;
         cp:minRecoveryEpisodes ?minRecEp ;
         cp:minRecoveryFrames ?minRecFrames ;
         cp:minCriticalPhaseFrames ?minCritFrames .
}
"""


@dataclass
class LongHorizonCheck(AxisCheck):
    atomic_rows: list[list[str]] = field(default_factory=list)
    level_rows: list[list[str]] = field(default_factory=list)
    recovery_rows: list[list[str]] = field(default_factory=list)
    total_episodes: int = 0
    total_scored_frames: int = 0

    def tables(self) -> list[ReportTable]:
        out: list[ReportTable] = []
        if self.atomic_rows:
            out.append(
                ReportTable(
                    title="Atomic Sub-Task Coverage (LH-SUBTASK)",
                    columns=["Atomic Instruction", "Episodes", "Min Eps", "Scored Frames", "Share", "Min Frames", "Status"],
                    rows=self.atomic_rows,
                    notes=[f"Total verified episodes: {self.total_episodes}; total scored frames: {self.total_scored_frames:,}"],
                )
            )
        if self.level_rows:
            out.append(
                ReportTable(
                    title="Bowl Stack-Level Coverage (subtask.level)",
                    columns=["Stack Level", "Episodes", "Min Eps", "Scored Frames", "Share", "Min Frames", "Status"],
                    rows=self.level_rows,
                )
            )
        if self.recovery_rows:
            out.append(
                ReportTable(
                    title="Critical Contact Phase & Recovery Coverage",
                    columns=["Factor", "Episodes", "Observed Frames", "Share", "Requirement", "Status"],
                    rows=self.recovery_rows,
                )
            )
        return out


def check_long_horizon_subtask(graph: Graph, dataset: URIRef, axis_name: str) -> LongHorizonCheck:
    episodes = list(graph.objects(dataset, CP.hasEpisode))
    total_episodes = len(episodes)

    task_eps: dict[str, set[int]] = defaultdict(set)
    task_frames: dict[str, int] = defaultdict(int)
    level_eps: dict[int, set[int]] = defaultdict(set)
    level_frames: dict[int, int] = defaultdict(int)
    total_scored = 0
    recovery_eps = 0
    total_recovery = 0
    critical_eps = 0
    total_critical = 0

    for ep in episodes:
        idx = int(graph.value(ep, CP["index"]))
        sc = graph.value(ep, CP.scoredFrames)
        if sc is not None:
            total_scored += int(sc)
        rc = graph.value(ep, CP.recoveryFrames)
        if rc is not None and int(rc) > 0:
            recovery_eps += 1
            total_recovery += int(rc)
        cr = graph.value(ep, CP.criticalPhaseFrames)
        if cr is not None and int(cr) > 0:
            critical_eps += 1
            total_critical += int(cr)

        for rec in graph.objects(ep, CP.hasSubtaskRecord):
            t_txt = str(graph.value(rec, CP.taskText))
            f_cnt = int(graph.value(rec, CP.scoredFrames))
            if f_cnt > 0:
                task_eps[t_txt].add(idx)
                task_frames[t_txt] += f_cnt

        for rec in graph.objects(ep, CP.hasStackLevelRecord):
            lvl = int(graph.value(rec, CP.stackLevel))
            f_cnt = int(graph.value(rec, CP.scoredFrames))
            if f_cnt > 0:
                level_eps[lvl].add(idx)
                level_frames[lvl] += f_cnt

    derived = Graph()
    derived.bind("cp", CP)
    findings: list[Finding] = []
    atomic_rows: list[list[str]] = []
    level_rows: list[list[str]] = []
    recovery_rows: list[list[str]] = []

    # 1. Atomic sub-task requirements
    atomic_reqs = list(graph.query(ATOMIC_REQS_QUERY, initNs={"cp": CP}, initBindings={"dataset": dataset}))
    atomic_reqs.sort(key=lambda r: str(r.taskText))
    for row in atomic_reqs:
        req_iri = row.req
        t_txt = str(row.taskText)
        min_ep = int(row.minEp)
        min_fr = int(row.minFrames)
        obs_ep = len(task_eps.get(t_txt, set()))
        obs_fr = task_frames.get(t_txt, 0)
        met = obs_ep >= min_ep and obs_fr >= min_fr
        derived.add((req_iri, CP.observedEpisodes, Literal(obs_ep, datatype=XSD.nonNegativeInteger)))
        derived.add((req_iri, CP.observedScoredFrames, Literal(obs_fr, datatype=XSD.nonNegativeInteger)))
        derived.add((req_iri, CP.requirementMet, Literal(met, datatype=XSD.boolean)))
        atomic_rows.append([
            t_txt,
            f"{obs_ep}",
            f">= {min_ep}",
            f"{obs_fr:,}",
            pct(obs_fr, total_scored) if total_scored else "0.0%",
            f">= {min_fr:,}",
            "met" if met else "NOT met",
        ])
        if not met:
            findings.append(
                Finding(
                    "Violation",
                    f"Atomic task '{t_txt}': observed {obs_ep} eps / {obs_fr:,} scored frames "
                    f"(required >= {min_ep} eps and >= {min_fr:,} frames)",
                    [str(req_iri)],
                    axis_name,
                )
            )

    # 2. Stack-level requirements
    level_reqs = list(graph.query(LEVEL_REQS_QUERY, initNs={"cp": CP}, initBindings={"dataset": dataset}))
    level_reqs.sort(key=lambda r: int(r.level))
    for row in level_reqs:
        req_iri = row.req
        lvl = int(row.level)
        min_ep = int(row.minEp)
        min_fr = int(row.minFrames)
        obs_ep = len(level_eps.get(lvl, set()))
        obs_fr = level_frames.get(lvl, 0)
        met = obs_ep >= min_ep and obs_fr >= min_fr
        derived.add((req_iri, CP.observedEpisodes, Literal(obs_ep, datatype=XSD.nonNegativeInteger)))
        derived.add((req_iri, CP.observedScoredFrames, Literal(obs_fr, datatype=XSD.nonNegativeInteger)))
        derived.add((req_iri, CP.requirementMet, Literal(met, datatype=XSD.boolean)))
        level_rows.append([
            f"Layer {lvl + 1} (level={lvl})",
            f"{obs_ep}",
            f">= {min_ep}",
            f"{obs_fr:,}",
            pct(obs_fr, total_scored) if total_scored else "0.0%",
            f">= {min_fr:,}",
            "met" if met else "NOT met",
        ])
        if not met:
            findings.append(
                Finding(
                    "Violation",
                    f"Stack level {lvl}: observed {obs_ep} eps / {obs_fr:,} scored frames "
                    f"(required >= {min_ep} eps and >= {min_fr:,} frames)",
                    [str(req_iri)],
                    axis_name,
                )
            )

    # 3. Recovery & critical-phase requirements
    rec_reqs = list(graph.query(RECOVERY_REQS_QUERY, initNs={"cp": CP}, initBindings={"dataset": dataset}))
    for row in rec_reqs:
        req_iri = row.req
        min_rec_ep = int(row.minRecEp)
        min_rec_fr = int(row.minRecFrames)
        min_crit_fr = int(row.minCritFrames)
        rec_met = recovery_eps >= min_rec_ep and total_recovery >= min_rec_fr
        crit_met = total_critical >= min_crit_fr
        both_met = rec_met and crit_met
        derived.add((req_iri, CP.observedEpisodes, Literal(recovery_eps, datatype=XSD.nonNegativeInteger)))
        derived.add((req_iri, CP.observedRecoveryFrames, Literal(total_recovery, datatype=XSD.nonNegativeInteger)))
        derived.add((req_iri, CP.observedCriticalPhaseFrames, Literal(total_critical, datatype=XSD.nonNegativeInteger)))
        derived.add((req_iri, CP.requirementMet, Literal(both_met, datatype=XSD.boolean)))

        recovery_rows.append([
            "RECAP Recovery Frames (subtask.recovery=1)",
            f"{recovery_eps}",
            f"{total_recovery:,}",
            pct(total_recovery, total_scored) if total_scored else "0.0%",
            f">= {min_rec_ep} eps, >= {min_rec_fr:,} frames",
            "met" if rec_met else "NOT met",
        ])
        recovery_rows.append([
            "Critical Contact Phases (1,2,5,6)",
            f"{critical_eps}",
            f"{total_critical:,}",
            pct(total_critical, total_scored) if total_scored else "0.0%",
            f">= {min_crit_fr:,} frames",
            "met" if crit_met else "NOT met",
        ])
        if not rec_met:
            findings.append(
                Finding(
                    "Violation",
                    f"Recovery coverage: observed {recovery_eps} eps / {total_recovery:,} frames "
                    f"(required >= {min_rec_ep} eps and >= {min_rec_fr:,} frames)",
                    [str(req_iri)],
                    axis_name,
                )
            )
        if not crit_met:
            findings.append(
                Finding(
                    "Violation",
                    f"Critical contact phases (1,2,5,6): observed {total_critical:,} frames "
                    f"(required >= {min_crit_fr:,} frames)",
                    [str(req_iri)],
                    axis_name,
                )
            )

    return LongHorizonCheck(
        axis=axis_name,
        findings=findings,
        derived=derived,
        atomic_rows=atomic_rows,
        level_rows=level_rows,
        recovery_rows=recovery_rows,
        total_episodes=total_episodes,
        total_scored_frames=total_scored,
    )
