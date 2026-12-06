"""Bounded local container metadata cache, keyed by file revision.

Metadata is only an estimate; actual cache/decode validation remains authoritative.
"""
import hashlib
import json
import os
import sqlite3
import time

MAX_ROWS = 50000
MAX_WORKING_SETS = 2


def _retain_working_sets(db, paths):
    """Protect the two most recent independent inventories without growing forever.

    A subset/superset replaces its prior inventory (e.g. changing a folder filter).
    The membership table is rewritten only for a new inventory, not each preview.
    """
    keys = sorted({os.fspath(p) for p in paths})
    if not keys:
        return
    inventory = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    db.execute("CREATE TABLE IF NOT EXISTS working_sets (id TEXT PRIMARY KEY, touched REAL NOT NULL, n INTEGER NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS working_paths (id TEXT NOT NULL, path TEXT NOT NULL, PRIMARY KEY(id,path))")
    db.execute("CREATE INDEX IF NOT EXISTS working_paths_path ON working_paths(path)")
    db.execute("BEGIN IMMEDIATE")
    if db.execute("SELECT 1 FROM working_sets WHERE id=?", (inventory,)).fetchone() is None:
        db.executemany("INSERT INTO working_paths VALUES (?,?)", ((inventory, p) for p in keys))
        # A filtered or expanded inventory supersedes the previous view of that dataset.
        overlaps = db.execute("""SELECT s.id, s.n, COUNT(*) FROM working_sets s
            JOIN working_paths old ON old.id=s.id
            JOIN working_paths cur ON cur.id=? AND cur.path=old.path
            GROUP BY s.id, s.n""", (inventory,)).fetchall()
        for old_id, old_n, overlap in overlaps:
            if overlap == min(old_n, len(keys)):
                db.execute("DELETE FROM working_paths WHERE id=?", (old_id,))
                db.execute("DELETE FROM working_sets WHERE id=?", (old_id,))
    db.execute("INSERT OR REPLACE INTO working_sets VALUES (?,?,?)", (inventory, time.time(), len(keys)))
    expired = db.execute("SELECT id FROM working_sets ORDER BY touched DESC, id DESC LIMIT -1 OFFSET ?", (MAX_WORKING_SETS,)).fetchall()
    db.executemany("DELETE FROM working_paths WHERE id=?", expired)
    db.executemany("DELETE FROM working_sets WHERE id=?", expired)
    total = db.execute("SELECT COUNT(*) FROM metadata").fetchone()[0]
    protected = db.execute("SELECT COUNT(*) FROM metadata m WHERE EXISTS (SELECT 1 FROM working_paths w WHERE w.path=m.path)").fetchone()[0]
    excess = total - max(MAX_ROWS, protected)
    if excess > 0:
        db.execute("""DELETE FROM metadata WHERE path IN (
            SELECT m.path FROM metadata m WHERE NOT EXISTS
                (SELECT 1 FROM working_paths w WHERE w.path=m.path)
            ORDER BY m.saved ASC LIMIT ?)""", (excess,))
    db.commit()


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
    pending_rows = []

    def flush_rows():
        if db is None or not pending_rows:
            return
        try:
            db.executemany("INSERT OR REPLACE INTO metadata VALUES (?,?,?,?)", pending_rows)
            db.commit()
        except sqlite3.Error:
            db.rollback()
        finally:
            pending_rows.clear()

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
                    pending_rows.append((path,key,json.dumps(facts),time.time()))
                    # Probe outside write transactions; hold the SQLite lock
                    # only while inserting a small group of completed results.
                    if len(pending_rows) >= 16:
                        flush_rows()
                except (ValueError, sqlite3.Error):
                    pass
        if db is not None:
            try:
                flush_rows()
                _retain_working_sets(db, paths)
            except sqlite3.Error:
                db.rollback()
    finally:
        if db is not None:
            db.close()
    return seen
