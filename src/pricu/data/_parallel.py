"""Parallel concept loading: compute independent concepts concurrently.

:func:`prefetch_concepts` fills a load call's :class:`~pricu.data.concepts._ConceptMemo`
with every requested concept and, for recursive concepts (``rec_cncpt``), every
sub-concept they load, using a pool of threads. The caller then runs its usual
serial code, which finds everything in the memo, so results are the same as a
serial load by construction: each concept is computed by the same
``_load_concept`` call with the same arguments, just earlier and on another
thread. The memo holds source column names; the public time-column rename
happens later, in the public loaders.

Scheduling follows the dependency graph: a concept is started only once all of
its sub-concepts are in the memo, so a worker never waits on another worker
(no deadlock, whatever ``n_workers`` is). Among the concepts that are ready,
those with the longest chain of dependent concepts above them start first (a
``sofa`` component before an unrelated vital sign).

Threads (not processes) are enough because Polars does its work outside the
GIL; the Polars thread pool is shared by all workers. More workers means more
tables in memory at the same time, so peak memory grows with ``n_workers``.

The graph only covers the sub-concepts declared in the concept dictionary.
Concepts that callbacks load internally (e.g. ``fwd_concept``) are computed
inside the concept that needs them, as in a serial load. A sub-concept whose
memo key the planner predicts wrongly is simply recomputed by its parent --
slower, never different.
"""

from __future__ import annotations

import heapq
import logging
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING

from pricu.config.loader import load_concept_cfg
from pricu.core.tables import BinMode, _Unset

if TYPE_CHECKING:
    from pricu.core.merge import PatientIds
    from pricu.data.concepts import _ConceptMemo
    from pricu.data.env import SourceEnv

logger = logging.getLogger(__name__)


@dataclass
class _Node:
    name: str
    interval: timedelta
    aggregate: bool | str | None
    order: int  # discovery order: deterministic tie-break
    deps: set[tuple] = field(default_factory=set)
    parents: set[tuple] = field(default_factory=set)


def plan_concepts(
    concept_names: list[str],
    *,
    interval: timedelta,
    aggregate: bool | str | None,
    key_for: Callable[[str, timedelta, bool | str | None], tuple],
) -> dict[tuple, _Node]:
    """Dependency graph of the concepts a load of *concept_names* computes.

    ``key_for(name, interval, aggregate)`` returns the memo key (the other key
    parts are fixed for one load call). Recursive concepts expand into their
    sub-concepts exactly as ``load_rec_concept`` loads them
    (``_sub_concept_calls``). Unknown names become leaves (loading them raises,
    as in a serial load). A dependency cycle is not expanded further.
    """
    from pricu.data.concepts import _sub_concept_calls

    nodes: dict[tuple, _Node] = {}
    expanding: set[tuple] = set()

    def visit(name: str, iv: timedelta, agg: bool | str | None) -> tuple:
        key = key_for(name, iv, agg)
        if key in nodes:
            return key
        node = nodes[key] = _Node(name, iv, agg, order=len(nodes))
        try:
            cfg = load_concept_cfg(name)
        except KeyError:
            return key
        if cfg.is_recursive and cfg.concepts:
            expanding.add(key)
            sub_iv, calls = _sub_concept_calls(cfg, iv, agg)
            for sub_name, sub_agg in calls:
                sub_key = visit(sub_name, sub_iv, sub_agg)
                if sub_key in expanding:  # cycle: leave it to the serial path
                    continue
                node.deps.add(sub_key)
                nodes[sub_key].parents.add(key)
            expanding.discard(key)
        return key

    for name in concept_names:
        visit(name, interval, aggregate)
    return nodes


def _chain_lengths(nodes: dict[tuple, _Node]) -> dict[tuple, int]:
    """Longest path from each node up to a requested concept (its scheduling priority)."""
    out: dict[tuple, int] = {}

    def up(key: tuple) -> int:
        if key not in out:
            out[key] = 0  # provisional (guards against cycles)
            parents = nodes[key].parents
            out[key] = 1 + max(up(p) for p in parents) if parents else 0
        return out[key]

    for key in nodes:
        up(key)
    return out


def prefetch_concepts(
    concept_names: list[str],
    env: SourceEnv,
    *,
    memo: _ConceptMemo,
    n_workers: int,
    interval: timedelta,
    bin_mode: BinMode,
    aggregate: bool | str | None,
    id_type: str | None,
    patient_ids: PatientIds | None,
    max_grid_span: timedelta | None | _Unset,
) -> None:
    """Compute *concept_names* and their sub-concepts into *memo* on *n_workers* threads.

    A concept that fails is recorded with ``memo.put_error`` so the caller's
    serial pass raises (or absorbs) exactly the error a serial load would have.
    """
    from pricu.data.concepts import _ConceptMemo, _load_concept, _patid_token

    patid = _patid_token(patient_ids)

    def key_for(name: str, iv: timedelta, agg: bool | str | None) -> tuple:
        return _ConceptMemo.make_key(
            name,
            interval=iv,
            bin_mode=bin_mode,
            aggregate=agg,
            id_type=id_type,
            patid_token=patid,
            max_grid_span=max_grid_span,
        )

    nodes = plan_concepts(concept_names, interval=interval, aggregate=aggregate, key_for=key_for)
    todo = {k for k in nodes if k not in memo}
    if not todo:
        return
    chain = _chain_lengths(nodes)
    waiting = {k: len(nodes[k].deps & todo) for k in todo}
    ready: list[tuple[int, int, tuple]] = []

    def push(key: tuple) -> None:
        heapq.heappush(ready, (-chain[key], nodes[key].order, key))

    for key, n_deps in waiting.items():
        if n_deps == 0:
            push(key)

    def run(key: tuple) -> None:
        node = nodes[key]
        _load_concept(
            node.name,
            env,
            interval=node.interval,
            bin_mode=bin_mode,
            aggregate=node.aggregate,
            id_type=id_type,
            patient_ids=patient_ids,
            max_grid_span=max_grid_span,
            _memo=memo,
        )

    logger.debug(
        "parallel load: %d concepts (%d requested) on %d workers",
        len(todo),
        len(concept_names),
        n_workers,
    )
    running: dict[Future[None], tuple] = {}
    ex = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="pricu-concept")
    try:
        while ready or running:
            while ready and len(running) < n_workers:
                key = heapq.heappop(ready)[2]
                running[ex.submit(run, key)] = key
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                key = running.pop(fut)
                exc = fut.exception()
                if exc is not None:
                    if not isinstance(exc, Exception):
                        raise exc  # KeyboardInterrupt / SystemExit: stop
                    memo.put_error(key, exc)
                for parent in nodes[key].parents:
                    if parent in waiting:
                        waiting[parent] -= 1
                        if waiting[parent] == 0:
                            push(parent)
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
