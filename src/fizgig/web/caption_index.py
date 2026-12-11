"""Disposable, persistent metadata cache for Caption Workbench directory scans."""
from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from concurrent.futures import ThreadPoolExecutor

_BATCH = 256


def signature(st):
    return ":".join(str(x) for x in (st.st_dev, st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino))


class FolderIndex:
    """Keep file enumeration authoritative; cache only unchanged file contents."""

    def __init__(self, db_path, folder):
        self.folder = os.fspath(folder)
        self.key = os.path.normcase(os.path.abspath(folder))
        with os.scandir(folder) as entries:
            self.entries = {os.path.normcase(e.name): e for e in entries}
        self.conn = None
        self.rows = {}
        self.pending = []
        self._pool = None
        self._pool_width = 0
        self._read_tuning = {}
        try:
            self.conn = sqlite3.connect(db_path, timeout=0.25)
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS metadata_v1 (folder TEXT, name TEXT, kind TEXT, "
                "sig TEXT, value TEXT, PRIMARY KEY(folder, name, kind))"
            )
            self.rows = {(name, kind): (sig, value) for name, kind, sig, value in
                         self.conn.execute("SELECT name, kind, sig, value FROM metadata_v1 WHERE folder=?",
                                           (self.key,))}
            # The directory snapshot is authoritative. Removed or renamed
            # files should not accumulate indefinitely in this disposable
            # index, increasing every subsequent scan's SQL and Python work.
            stale = {name for name, kind in self.rows if name not in self.entries}
            if stale:
                with self.conn:
                    self.conn.executemany(
                        "DELETE FROM metadata_v1 WHERE folder=? AND name=?",
                        ((self.key, name) for name in stale),
                    )
                self.rows = {k: v for k, v in self.rows.items() if k[0] not in stale}
        except (OSError, sqlite3.Error):
            self._disable()

    def _disable(self):
        if self.conn is not None:
            self.conn.close()
        self.conn = None
        self.rows.clear()
        self.pending.clear()

    @property
    def names(self):
        return [e.name for e in self.entries.values()]

    def read(self, name, kind, reader):
        return self.read_many([(name, kind, reader)])[0]

    def read_many(self, requests, cancel=None):
        """Resolve a bounded batch, parallelizing only actual cache misses.

        Directory metadata and SQLite stay on the calling thread. Duplicate
        requests share one read; cache hits never enter the executor.
        """
        def check():
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Caption indexing canceled")

        results = [None] * len(requests)
        misses = {}
        for i, (name, kind, reader) in enumerate(requests):
            check()
            key = os.path.normcase(name)
            entry = self.entries.get(key)
            if entry is None:
                continue
            path = os.path.join(self.folder, entry.name)
            try:
                # DirEntry.stat caches a result for the life of a scan. A caption
                # or mask can be replaced atomically while a long scan is active.
                st = os.stat(path)
                if not stat.S_ISREG(st.st_mode):
                    continue
                before = signature(st)
            except OSError:
                continue
            hit = self.rows.get((key, kind))
            if hit and hit[0] == before:
                try:
                    results[i] = json.loads(hit[1])
                    continue
                except (TypeError, ValueError):
                    pass
            k = (key, kind)
            if k in misses:
                misses[k][4].append(i)
            else:
                misses[k] = (path, before, reader, k, [i])

        def read_file(job):
            path, _, reader, _, _ = job
            for _ in range(3):
                check()
                try:
                    before = signature(os.stat(path))
                    value = reader(path)
                    after = signature(os.stat(path))
                except OSError:
                    return None, None
                if before == after:
                    return value, after
            # No stable generation: retry the scan rather than publishing a
            # caption assembled from bytes that changed under the reader.
            raise RuntimeError(f"File changed repeatedly during caption indexing: {path}")

        def record(job, result):
            check()
            path, _, _, (key, kind), positions = job
            value, before = result
            for i in positions:
                results[i] = value
            if value is not None and self.conn is not None:
                try:
                    if signature(os.stat(path)) == before:
                        encoded = json.dumps(value, ensure_ascii=True)
                        self.rows[(key, kind)] = (before, encoded)
                        self.pending.append((self.key, key, kind, before, encoded))
                        if len(self.pending) >= _BATCH:
                            self.flush()
                except OSError:
                    pass

        jobs = list(misses.values())
        # Sample cold-read latency by metadata kind. Tiny local files are
        # usually faster serially; try two and then four workers only if the
        # measured throughput improves. Cache hits are never timed here.
        kinds = tuple(sorted({job[3][1] for job in jobs}))
        policy = self._read_tuning.setdefault(kinds, {"width": 1, "best_width": 1, "best": None, "settled": False})
        sample = len(jobs) >= 16
        workers = policy["width"] if sample else 1
        began = time.perf_counter()
        if workers == 1:
            for job in jobs:
                record(job, read_file(job))
        else:
            if self._pool_width != workers:
                self._close_pool()
                self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="caption-index")
                self._pool_width = workers
            for job, value in zip(jobs, self._pool.map(read_file, jobs)):
                record(job, value)
        if sample and not policy["settled"]:
            rate = (time.perf_counter() - began) / len(jobs)
            if policy["best"] is None:
                policy["best"] = rate
                # Avoid creating threads for sub-millisecond metadata reads.
                if rate >= 0.00025:
                    policy["width"] = 2
                else:
                    policy["settled"] = True
            elif rate < policy["best"] * 0.90:
                policy["best"], policy["best_width"] = rate, workers
                if workers < 4:
                    policy["width"] = 4
                else:
                    policy["settled"] = True
            else:
                policy["width"] = policy["best_width"]
                policy["settled"] = True
        return results

    def _close_pool(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        self._pool = None
        self._pool_width = 0

    def flush(self):
        if self.conn is None or not self.pending:
            return
        try:
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO metadata_v1(folder,name,kind,sig,value) VALUES (?,?,?,?,?)",
                    self.pending,
                )
            self.pending.clear()
        except sqlite3.Error:
            self._disable()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._close_pool()
        if self.conn is not None:
            self.flush()
        self._disable()
