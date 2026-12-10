from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import Future
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, log2
from random import Random
from sys import getsizeof
from threading import Condition
from time import perf_counter
from weakref import WeakSet

import numpy as np


@dataclass(frozen=True)
class Request:
    population: tuple
    keys: tuple
    measure: tuple = ("count",)

    def covers(self, other):
        return (
            self.population == other.population
            and self.measure == other.measure
            and set(other.keys).issubset(self.keys)
        )


@dataclass(frozen=True)
class Total:
    numerator: Fraction | int
    denominator: int

    def __add__(self, other):
        if other == 0:
            return self
        return Total(self.numerator + other.numerator, self.denominator + other.denominator)

    __radd__ = __add__


class Dispatch:
    def __init__(self, engine, batch):
        self.engine = engine
        self.batch = batch

    def __enter__(self):
        self.engine.running = True

    def __exit__(self, kind, error, traceback):
        self.engine.running = False
        if error is not None:
            for *_, future in self.batch:
                if not future.done():
                    future.set_exception(error)
        self.engine.cv.notify_all()
        return isinstance(error, Exception)


def project(table, source, target):
    if source == target:
        return table.copy()
    pos = [source.index(k) for k in target]
    result = Counter()
    for group, n in table.items():
        result[tuple(group[i] for i in pos)] += n
    return dict(result)


def size(table, key):
    return (
        getsizeof(table)
        + getsizeof(key)
        + getsizeof(key.population)
        + getsizeof(key.keys)
        + sum(
            getsizeof(g)
            + sum(map(getsizeof, g))
            + getsizeof(n)
            + (getsizeof(n.numerator) + getsizeof(n.denominator) if isinstance(n, Total) else 0)
            for g, n in table.items()
        )
    )


class Execution:
    def __init__(
        self,
        store,
        mode="aewo",
        capacity=8 << 20,
        wait_ms=2.0,
        latency_weight=1.0,
        history=2048,
        lookahead=3,
        policy_version="initial",
    ):
        if (
            mode not in {"independent", "exact", "aewo"}
            or capacity < 0
            or history < 1
            or lookahead < 1
        ):
            raise ValueError("invalid execution configuration")
        if any(not isfinite(v) or v < 0 for v in (wait_ms, latency_weight)):
            raise ValueError("invalid scheduler costs")
        self.store, self.mode, self.capacity = store, mode, int(capacity)
        self.delay, self.weight, self.lookahead = wait_ms / 1000, latency_weight, lookahead
        self.version = str(policy_version)
        self.samples = deque(maxlen=history)
        self.index = defaultdict(deque)
        self.serial = 0
        self.errors = deque(maxlen=64)
        self.access_cost = {"exact": 1e-7, "projection": 1e-7, "change": 1e-10}
        self.cache, self.cost, self.bytes = OrderedDict(), {}, 0
        self.stats, self.sessions = Counter(), WeakSet()
        self.cv, self.pending, self.running = Condition(), [], False

    def session(self):
        with self.cv:
            s = Session(self)
            self.sessions.add(s)
            return s

    def report(self):
        with self.cv:
            work = sum(
                self.stats[k]
                for k in (
                    "service_seconds",
                    "evidence_seconds",
                    "operator_seconds",
                    "retrieval_seconds",
                    "admission_seconds",
                )
            )
            return dict(
                {
                    "requests": 0,
                    "rollups": 0,
                    "logical_steps": 0,
                    "physical_scans": 0,
                    "exact_hits": 0,
                    "shared_requests": 0,
                    "evidence_rows": 0,
                }
                | dict(self.stats),
                cache_bytes=self.bytes,
                mode=self.mode,
                capacity=self.capacity,
                measured_work_seconds=work,
                grouped_cost_seconds=work + self.weight * self.stats["latency_seconds"],
            )

    def reset_policy(self, version):
        with self.cv:
            self.version = str(version)

    def observe(self, session, q, now):
        dt = session.generation_seconds
        session.generation_seconds = 0.0
        forecast = self.scenarios(session)
        if forecast:
            weights = Counter()
            for seq, w in forecast:
                if seq:
                    weights[seq[0][0]] += w
            z = sum(weights.values())
            if z:
                self.errors.append(
                    sum(
                        abs(float(k == q) - weights[k] / z) * self.cost.get(k, 0.0)
                        for k in set(weights) | {q}
                    )
                )
        for index, (context, continuation, version, serial) in enumerate(
            reversed(session.open_records)
        ):
            if index >= self.lookahead:
                break
            continuation.append((q, dt))
        if len(self.samples) == self.samples.maxlen:
            expired = self.samples[0]
            for d in (1, 2, 3):
                k = expired[0][:d]
                self.index[k].popleft()
                if not self.index[k]:
                    del self.index[k]
        self.serial += 1
        row = (session.context(), [(q, dt)], self.version, self.serial)
        self.samples.append(row)
        for d in (1, 2, 3):
            self.index[row[0][:d]].append(row)
        session.open_records.append(row)

    def scenarios(self, session):
        ctx = session.context()
        for depth in (3, 2, 1):
            selected = []
            for c, seq, v, serial in reversed(self.index.get(ctx[:depth], ())):
                selected.append(
                    (
                        seq[: min(self.lookahead, session.remaining)],
                        (0.97 ** min(self.serial - serial, 2000))
                        * (1 if v == self.version else 0.2),
                    )
                )
                if len(selected) == 16:
                    break
            if len(selected) >= 2:
                return selected
        return []

    def demand(self):
        demand = Counter(row[1] for row in self.pending)
        for s in self.sessions:
            if not s.active:
                continue
            rows = self.scenarios(s)
            if s.busy:
                rows = [(seq, w) for seq, w in rows if seq and seq[0][0] == s.issued]
            z = sum(w for _, w in rows)
            for seq, w in rows:
                for q, _ in seq[1:] if s.busy else seq:
                    demand[q] += w / z
        return demand

    def lookup(self, q):
        start = perf_counter()
        if self.mode != "independent" and q in self.cache:
            self.stats["exact_hits"] += 1
            self.cache.move_to_end(q)
            result = self.cache[q][0].copy()
            self.access_cost["exact"] = 0.8 * self.access_cost["exact"] + 0.2 * (
                perf_counter() - start
            ) / max(1, len(result))
            return result
        if self.mode == "aewo":
            eligible = [k for k in self.cache if k.covers(q)]
            if eligible:
                k = min(eligible, key=lambda k: len(self.cache[k][0]))
                self.stats["rollups"] += 1
                result = project(self.cache[k][0], k.keys, q.keys)
                self.access_cost["projection"] = 0.8 * self.access_cost["projection"] + 0.2 * (
                    perf_counter() - start
                ) / max(1, len(self.cache[k][0]))
                return result
        return None

    def retain(self, q, table, cost):
        if self.mode == "independent" or q in self.cache:
            return
        n = size(table, q)
        if n > self.capacity:
            return
        victims = list(self.cache)
        if self.mode == "aewo" and any(self.scenarios(s) for s in self.sessions if s.active):
            demand = self.demand()
            demand.setdefault(q, 0.0)

            def benefit(keys):
                total = 0.0
                for f, frequency in demand.items():
                    baseline = self.cost.get(f, cost)
                    accesses = [baseline]
                    for k in keys:
                        if k.covers(f):
                            cells = len(table if k == q else self.cache[k][0])
                            accesses.append(
                                self.access_cost["exact" if k == f else "projection"]
                                * max(1, cells)
                            )
                    total += frequency * (baseline - min(accesses))
                return total

            old = set(victims)
            old_value = benefit(old)
            victims = victims[:16] if self.bytes + n > self.capacity else []
            victims.sort(key=lambda k: (old_value - benefit(old - {k})) / self.cache[k][1])
            retained = old.copy()
            usage = self.bytes + n
            for k in victims:
                if usage <= self.capacity:
                    break
                usage -= self.cache[k][1]
                retained.remove(k)
            if usage > self.capacity:
                return
            gain = benefit(retained | {q}) - old_value
            margin = sum(self.errors) / max(1, len(self.errors))
            if (
                gain
                <= self.access_cost["change"] * (n + sum(self.cache[k][1] for k in old - retained))
                + margin
            ):
                return
        start = perf_counter()
        while self.bytes + n > self.capacity:
            self.bytes -= self.cache.pop(victims.pop(0))[1]
        self.cache[q] = (table, n)
        self.bytes += n
        self.access_cost["change"] = 0.8 * self.access_cost["change"] + 0.2 * (
            perf_counter() - start
        ) / max(1, n)

    def waiting(self, now):
        if self.mode != "aewo" or not self.delay:
            return 0.0
        expiry = min(row[3] + self.delay for row in self.pending)
        bound = expiry - now
        if bound <= 0:
            return 0.0
        head = self.pending[0][1]
        ready = [
            q
            for _, q, *_ in self.pending
            if (q.population, q.measure) == (head.population, head.measure)
        ]
        candidates = []
        for s in self.sessions:
            if not s.active or s.busy or not s.generating:
                continue
            elapsed = now - s.delivered
            rows = [(seq[0], w) for seq, w in self.scenarios(s) if seq and seq[0][1] >= elapsed]
            total = sum(w for _, w in rows)
            if total:
                candidates.append(
                    ([(dt - elapsed, f) for (f, dt), _ in rows], [w / total for _, w in rows])
                )
        if not candidates:
            return 0.0
        rng = Random(self.serial)
        scenarios = [
            sorted(
                (
                    when
                    for opts, weights in candidates
                    for when in rng.choices(opts, weights, k=1)
                    if not any(k.covers(when[1]) for k in self.cache)
                ),
                key=lambda item: item[0],
            )
            for _ in range(8)
        ]

        def objective(t):
            total = 0.0
            for arrivals in scenarios:
                queue = [(0.0, q) for q in ready] + arrivals
                clock = t
                while queue:
                    at, first = queue[0]
                    clock = max(clock, at)
                    batch = [
                        row
                        for row in queue
                        if row[0] <= clock
                        and (row[1].population, row[1].measure) == (first.population, first.measure)
                    ]
                    chosen = set(batch)
                    queue = [row for row in queue if row not in chosen]
                    work = max(self.cost.get(q, 1e-5) for _, q in batch)
                    clock += work
                    total += work + self.weight * sum(clock - at for at, _ in batch)
            return total

        return min((0.0, bound / 2, bound), key=objective)

    def execute(self, session, region, keys, measure=("count",)):
        if region.snapshot is not self.store.snapshot:
            raise ValueError("region belongs to a different snapshot")
        if len(keys) != len(set(keys)) or any(
            k not in self.store.exploration_columns for k in keys
        ):
            raise ValueError("invalid grouping keys")
        q = Request(region.signature, tuple(keys), measure)
        start = perf_counter()
        future = Future()
        with self.cv:
            if session.busy:
                raise RuntimeError("dependent request submitted before its predecessor returned")
            if self.mode == "aewo":
                self.observe(session, q, start)
            session.busy = True
            session.issued = q
            self.stats["requests"] += 1
            try:
                t_lookup = perf_counter()
                hit = self.lookup(q)
                self.stats["retrieval_seconds"] += perf_counter() - t_lookup
                if hit is not None:
                    return hit
                self.pending.append((session, q, region, start, future))
                self.cv.notify_all()
                while not future.done():
                    if self.running:
                        self.cv.wait()
                        continue
                    for row in self.pending.copy():
                        if self.cache and any(
                            k == row[1] or self.mode == "aewo" and k.covers(row[1])
                            for k in self.cache
                        ):
                            tic = perf_counter()
                            row[4].set_result(self.lookup(row[1]))
                            self.stats["retrieval_seconds"] += perf_counter() - tic
                            self.pending.remove(row)
                            self.cv.notify_all()
                    if future.done():
                        break
                    delay = self.waiting(perf_counter())
                    if delay > 0:
                        before = perf_counter()
                        self.cv.wait(delay)
                        self.stats["scheduler_wait_seconds"] += perf_counter() - before
                        continue
                    head = self.pending[0][1]
                    batch = [
                        row
                        for row in self.pending
                        if self.mode == "aewo"
                        and row[1].population == head.population
                        and row[1].measure == head.measure
                    ] or self.pending[:1]
                    chosen = {id(row) for row in batch}
                    self.pending = [row for row in self.pending if id(row) not in chosen]
                    with Dispatch(self, batch):
                        self.cv.release()
                        try:
                            t0 = perf_counter()
                            answers, groups = self.scan(batch)
                            cost = perf_counter() - t0
                        finally:
                            self.cv.acquire()
                        self.stats.update(
                            physical_scans=1,
                            input_rows=batch[0][2].row_count,
                            service_seconds=cost,
                            shared_requests=len(batch) - 1,
                        )
                        t_admit = perf_counter()
                        for query, table in groups.items():
                            old = self.cost.get(query)
                            if len(self.cost) >= 2048 and query not in self.cost:
                                self.cost.pop(next(iter(self.cost)))
                            self.cost[query] = cost if old is None else 0.8 * old + 0.2 * cost
                            self.retain(query, table, cost)
                        self.stats["admission_seconds"] += perf_counter() - t_admit
                        for row, answer in zip(batch, answers, strict=True):
                            row[4].set_result(answer)
                return future.result()
            finally:
                session.busy = False
                session.issued = None
                self.stats["latency_seconds"] += perf_counter() - start

    def scan(self, batch):
        region = batch[0][2]
        keys = tuple(dict.fromkeys(k for _, q, *_ in batch for k in q.keys))
        measure = batch[0][1].measure
        if measure != ("count",):
            kind, column, *args = measure
            db = self.store._bin_codes if kind == "proportion" else self.store._frame
            data = db.loc[region.row_indices, column].to_numpy()
            groups = (
                self.store._bin_codes.loc[region.row_indices, list(keys)].to_numpy()
                if keys
                else ((),) * len(data)
            )
            table = {}
            for group, value in zip(groups, data):
                group = tuple(map(int, group))
                valid = value >= 0 if kind == "proportion" else np.isfinite(value)
                add = (
                    (int(value == args[0]) if kind == "proportion" else Fraction(float(value)))
                    if valid
                    else 0
                )
                table[group] = table.get(group, 0) + Total(add, int(valid))
        elif keys:
            values = self.store._bin_codes.loc[region.row_indices, list(keys)].to_numpy()
            if len(keys) == 1:
                counts = np.bincount(values[:, 0].astype(np.int64) + 1)
                table = {(int(i) - 1,): int(counts[i]) for i in np.flatnonzero(counts)}
            else:
                groups, counts = np.unique(values, axis=0, return_counts=True)
                table = {tuple(map(int, g)): int(n) for g, n in zip(groups, counts)}
        else:
            table = {(): region.row_count} if region.row_count else {}
        results = {q: project(table, keys, q.keys) for q in dict.fromkeys(row[1] for row in batch)}
        answers = [results[row[1]].copy() for row in batch]
        if len(batch) > 1:
            results[Request(batch[0][1].population, keys, measure)] = table
        return answers, results


class Session:
    _wade_execution = None

    def __init__(self, engine):
        self.engine = engine
        self.operators = deque(maxlen=3)
        self.open_records = deque(maxlen=engine.lookahead)
        self.feature = ()
        self.remaining = 1
        self.busy = self.generating = False
        self.issued = None
        self.capture = False
        self.records = {}
        self.active = True
        self.generation_seconds = 0.0
        self.delivered = perf_counter()

    def __getattr__(self, name):
        return getattr(self.engine.store, name)

    def context(self):
        return (
            tuple(self.operators)[-1:],
            self.feature,
            (tuple(self.operators), self.remaining // 5),
        )

    def reset_history(self, horizon):
        with self.engine.cv:
            self.operators.clear()
            self.open_records.clear()
            self.records.clear()
            self.feature = ()
            self.remaining = horizon
            self.active = True
            self.generating = False
            self.generation_seconds = 0.0
            self.delivered = perf_counter()

    def decision_ready(self):
        with self.engine.cv:
            self.generating = self.active
            self.delivered = perf_counter()
            self.engine.cv.notify_all()

    def decision_made(self):
        with self.engine.cv:
            if self.generating:
                self.generation_seconds = max(0.0, perf_counter() - self.delivered)
            self.generating = False
            self.engine.cv.notify_all()

    def begin_action(self):
        with self.engine.cv:
            self.decision_made()
            self.engine.stats["logical_steps"] += 1
            self.records = {}

    def finish_action(self, action, candidates, done):
        with self.engine.cv:
            self.operators.append((action.operator.value, action.column))
            self.feature = (
                len(candidates),
                tuple((r.signature, int(log2(1 + r.row_count))) for r in candidates[:2]),
            )
            self.remaining = max(0, self.remaining - 1)
            self.active = not done
            if not self.capture and not done:
                self.decision_ready()
            self.engine.cv.notify_all()

    def counts(self, region, keys):
        return self.engine.execute(self, region, keys)

    def aggregate(self, region, keys, measure):
        measure = tuple(measure)
        if measure == ("count",):
            return self.counts(region, keys)
        if (
            len(measure) < 2
            or measure[1] not in self.exploration_columns
            or not (
                measure[0] in ("avg", "sum")
                and len(measure) == 2
                or measure[0] == "proportion"
                and len(measure) == 3
                and 0 <= measure[2] < self.bin_count(measure[1])
            )
        ):
            raise ValueError("unsupported aggregate")
        kind = measure[0]
        state = ("numeric", measure[1]) if kind in ("avg", "sum") else measure
        totals = self.engine.execute(self, region, keys, state)
        if not keys and not totals:
            return {(): None}
        return {
            g: float(v.numerator / (1 if kind == "sum" else v.denominator))
            if v.denominator
            else None
            for g, v in totals.items()
        }

    def bin_counts(self, region, column):
        result = np.zeros(self.bin_count(column), dtype=np.float64)
        for (i,), n in self.counts(region, (column,)).items():
            if i >= 0:
                result[i] = n
        return result

    def observed(self, region, column):
        if region.snapshot is not self.engine.store.snapshot:
            raise ValueError("region belongs to a different snapshot")
        key = (region.signature, column)
        if key not in self.records:
            counts = self.bin_counts(region, column).astype(int).tolist()
            tic = perf_counter()
            data = self._frame.loc[region.row_indices, column].to_numpy(dtype=float)
            finite = data[np.isfinite(data)]
            record = {
                "valid_count": len(finite),
                "missing_count": region.row_count - len(finite),
                "mean": float(finite.mean()) if len(finite) else None,
                "std": float(finite.std()) if len(finite) else None,
                "bin_counts": counts,
            }
            with self.engine.cv:
                self.engine.stats["evidence_rows"] += region.row_count
                self.engine.stats["evidence_seconds"] += perf_counter() - tic
            self.records[key] = record
        return self.records[key]

    def facet(self, candidate, column, limit=10):
        if column in candidate.predicate_columns or limit <= 0:
            return self.engine.store.facet(candidate, column, limit)
        from kreda.envs.galaxy_store import SetPredicate

        counts = self.counts(candidate, (column,))
        bins = sorted(((-n, i) for (i,), n in counts.items() if i >= 0))
        return [
            self._candidate((*candidate.predicates, SetPredicate(column, i)))
            for _, i in bins[:limit]
        ]

    def _timed(self, name, *args):
        start = perf_counter()
        try:
            return getattr(self.engine.store, name)(*args)
        finally:
            with self.engine.cv:
                self.engine.stats["operator_seconds"] += perf_counter() - start

    def _candidate(self, predicates):
        return self._timed("_candidate", predicates)

    def supersets(self, candidate, limit=3):
        return self._timed("supersets", candidate, limit)

    def neighbors(self, candidate, column):
        return self._timed("neighbors", candidate, column)

    def distribution(self, candidate):
        return self._timed("distribution", candidate)
