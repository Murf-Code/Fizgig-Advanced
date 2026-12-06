"""Bounded local container metadata cache, keyed by file revision.

Metadata is only an estimate; actual cache/decode validation remains authoritative.
"""
import json
import os
import sqlite3
import time

MAX_ROWS = 50000


def read_many(paths, revision, probe, *, cache_path=None, max_new=32, seconds=12):
    if cache_path is None:
        from fizgig.user_data import USER_DATA
        cache_path = os.path.join(USER_DATA, "clip_metadata.sqlite3")
    paths = tuple(dict.fromkeys(paths))
    db = None
    try:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        db = sqlite3.connect(cache_path, timeout=1)
        db.execute("CREATE TABLE IF NOT EXISTS metadata (path TEXT PRIMARY KEY, revision TEXT NOT NULL, facts TEXT NOT NULL, saved REAL NOT NULL)")
    except (OSError, sqlite3.Error):
        if db is not None:
            db.close()
        db = None
    deadline = time.monotonic() + seconds
    seen = {}
    count = 0
    try:
        for path in paths:
            rev = revision(path)
            if rev is None:
                continue
            key = json.dumps(rev)
            if db is not None:
                try:
                    row = db.execute("SELECT facts, saved FROM metadata WHERE path=? AND revision=?", (path,key)).fetchone()
                    if row:
                        facts = json.loads(row[0])
                        if facts is not None:
                            seen[path] = facts
                            continue
                        if time.time() - row[1] < 300:
                            continue  # transient unreadable clip: try again later, do not starve later files
                except (ValueError, sqlite3.Error):
                    pass
            remaining = deadline-time.monotonic()
            if count >= max_new or remaining <= 0:
                continue
            count += 1
            try:
                facts = probe(path, timeout=min(2.,remaining))
                if revision(path) != rev:
                    continue
            except Exception:
                facts = None
            if facts is not None:
                seen[path] = facts
            if db is not None:
                try:
                    db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?,?,?)", (path,key,json.dumps(facts),time.time()))
                    # Keep transactions short without a durable commit per clip.
                    if count % 16 == 0:
                        db.commit()
                except (ValueError, sqlite3.Error):
                    pass
        if db is not None:
            try:
                db.commit()
                total = db.execute("SELECT COUNT(*) FROM metadata").fetchone()[0]
                if total > MAX_ROWS:
                    # Never evict the dataset currently being resolved. A dataset
                    # larger than the normal cache limit needs room for its own
                    # records; inactive records still share the normal bound.
                    db.execute("CREATE TEMP TABLE active_paths (path TEXT PRIMARY KEY)")
                    db.executemany("INSERT OR IGNORE INTO active_paths VALUES (?)",
                                   ((os.fspath(path),) for path in paths))
                    active = db.execute("SELECT COUNT(*) FROM metadata JOIN active_paths USING(path)").fetchone()[0]
                    excess = total - max(MAX_ROWS, active)
                    if excess > 0:
                        db.execute("""DELETE FROM metadata WHERE path IN (
                            SELECT m.path FROM metadata m LEFT JOIN active_paths a ON m.path=a.path
                            WHERE a.path IS NULL ORDER BY m.saved ASC LIMIT ?)""", (excess,))
                db.commit()
            except sqlite3.Error:
                pass
    finally:
        if db is not None:
            db.close()
    return seen
