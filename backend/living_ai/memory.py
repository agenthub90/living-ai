"""Long-term memory: SQLite with full-text search, one row per fact, separated by user."""
import json, re, sqlite3, time


class MemoryStore:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, user TEXT NOT NULL, text TEXT NOT NULL,
            created REAL NOT NULL, expires REAL);
        CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(text, content='facts', content_rowid='id', prefix='2 3');
        CREATE TRIGGER IF NOT EXISTS f_i AFTER INSERT ON facts BEGIN
            INSERT INTO facts_fts(rowid,text) VALUES(new.id,new.text); END;
        CREATE TRIGGER IF NOT EXISTS f_d AFTER DELETE ON facts BEGIN
            INSERT INTO facts_fts(facts_fts,rowid,text) VALUES('delete',old.id,old.text); END;
        CREATE TRIGGER IF NOT EXISTS f_u AFTER UPDATE ON facts BEGIN
            INSERT INTO facts_fts(facts_fts,rowid,text) VALUES('delete',old.id,old.text);
            INSERT INTO facts_fts(rowid,text) VALUES(new.id,new.text); END;
        CREATE TABLE IF NOT EXISTS turns(id INTEGER PRIMARY KEY, user TEXT, avatar TEXT, role TEXT, text TEXT, at REAL);
        CREATE TABLE IF NOT EXISTS usage(id INTEGER PRIMARY KEY, at REAL, provider TEXT, kind TEXT, amount REAL, usd REAL);
        """)

    def remember(self, user, text, days=None):
        text = text.strip()
        old = self.db.execute("SELECT id FROM facts WHERE user=? AND text=?", (user, text)).fetchone()
        if old:
            return old[0]
        now = time.time()
        with self.db:
            return self.db.execute("INSERT INTO facts(user,text,created,expires) VALUES(?,?,?,?)",
                                   (user, text, now, now + days * 86400 if days else None)).lastrowid

    def list(self, user):
        self.prune()
        return [{"id": i, "text": t, "created": c} for i, t, c in self.db.execute(
            "SELECT id,text,created FROM facts WHERE user=? ORDER BY id DESC", (user,))]

    def edit(self, user, id_, text):
        with self.db:
            return self.db.execute("UPDATE facts SET text=? WHERE id=? AND user=?", (text, id_, user)).rowcount == 1

    def forget(self, user, id_):
        with self.db:
            return self.db.execute("DELETE FROM facts WHERE id=? AND user=?", (id_, user)).rowcount == 1

    def recall(self, user, query, limit=5):
        # Hebrew glues ה/ב/ל/ש... to words, so also search without the first letter, by prefix
        words = [w for w in re.findall(r"\w+", query) if len(w) > 2]
        terms = {t for w in words for t in (w, w[1:] if len(w) > 3 and w[0] in "הבלשמכו" else w)}
        if not terms:
            return []
        q = " OR ".join(f'"{t}"*' for t in terms)
        return [r[0] for r in self.db.execute(
            "SELECT f.text FROM facts_fts JOIN facts f ON f.id=facts_fts.rowid WHERE facts_fts MATCH ? AND f.user=? "
            "AND (f.expires IS NULL OR f.expires>?) ORDER BY rank LIMIT ?", (q, user, time.time(), limit))]

    def known(self, user, query, limit=12):
        """What fits the question first, then the newest facts."""
        new = [r[0] for r in self.db.execute("SELECT text FROM facts WHERE user=? AND (expires IS NULL OR expires>?) "
                                             "ORDER BY id DESC LIMIT ?", (user, time.time(), limit))]
        return list(dict.fromkeys(self.recall(user, query) + new))[:limit]

    def add_turn(self, user, avatar, role, text):
        with self.db:
            self.db.execute("INSERT INTO turns(user,avatar,role,text,at) VALUES(?,?,?,?,?)",
                            (user, avatar, role, text, time.time()))

    def extend_turn(self, user, avatar, old, new):
        """The same sentence went on: its last row grows instead of being written twice."""
        with self.db:
            self.db.execute("UPDATE turns SET text=? WHERE id=(SELECT max(id) FROM turns WHERE user=? AND avatar=? AND role='user' AND text=?)",
                            (new, user, avatar, old))

    def recent(self, user, avatar, limit=20, max_age_h=12):
        rows = self.db.execute("SELECT role,text FROM turns WHERE user=? AND avatar=? AND at>? ORDER BY id DESC LIMIT ?",
                               (user, avatar, time.time() - max_age_h * 3600, limit)).fetchall()
        return [{"role": r, "content": t} for r, t in reversed(rows)]

    def clear_turns(self, user):
        with self.db:
            self.db.execute("DELETE FROM turns WHERE user=?", (user,))

    def prune(self, turn_days=30):
        now = time.time()
        with self.db:
            self.db.execute("DELETE FROM facts WHERE expires<?", (now,))
            self.db.execute("DELETE FROM turns WHERE at<?", (now - turn_days * 86400,))
