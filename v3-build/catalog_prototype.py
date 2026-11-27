"""Prototype: keeping a v3 index current while connector documents change, plus people search.

USearch v3 has no per-entry delete, so an update writes the new version's chunks under fresh
keys and flips one pointer in a metadata store; a predicate hides every chunk that is not the
live version or that the caller may not read. Dead chunks are dropped by a periodic rebuild.
"""

import uuid
import numpy as np
import usearch
from usearch import Arena, DenseIndex, DenseMetric, Key, Scalar, SequenceIndex, SequenceMetric
from usearch.keys import keys_to_integers

rng = np.random.default_rng(1)
pool = usearch.Executor.for_ram()
D = 64


def embed(text: str) -> np.ndarray:
    """Stand-in for an embedding model: a stable pseudo-random unit vector per text."""
    v = np.random.default_rng(abs(hash(text)) % 2**32).standard_normal(D).astype(np.float32)
    return v / np.linalg.norm(v)


# --- Metadata store (in real life: Postgres/SQLite). The index holds only vectors & keys. ---
chunks = {}         # chunk key (int) -> {"doc": doc_id, "version": n, "text": ...}
live_version = {}   # doc_id -> current version
doc_acl = {}        # doc_id -> set of groups allowed to read it

index = DenseIndex.init_ram(D, DenseMetric.ANGULAR, Scalar.BF16)


def upsert_document(doc_id, version, chunk_texts, acl):
    """One connector event. Chunks land as one batch: visible all at once, or not at all."""
    keys = [uuid.uuid4().int for _ in chunk_texts]
    for k, text in zip(keys, chunk_texts):
        chunks[k] = {"doc": doc_id, "version": version, "text": text}
    index.on(pool).insert([Key(k) for k in keys], np.stack([embed(t) for t in chunk_texts]))
    # The switch: one metadata write makes the new version live and hides the old one.
    live_version[doc_id] = version
    doc_acl[doc_id] = acl


def delete_document(doc_id):
    live_version.pop(doc_id, None)  # chunks stay in the graph, invisible, until the rebuild


def visible_to(groups):
    def admit(key):
        meta = chunks.get(int(key))
        return (meta is not None and live_version.get(meta["doc"]) == meta["version"]
                and bool(doc_acl[meta["doc"]] & groups))
    return admit


def search(text, groups, k=3):
    m = index.on(pool).search(embed(text), k, Arena(), predicate=visible_to(groups))
    n = int(np.asarray(m.counts)[0])
    return [chunks[int.from_bytes(row.tobytes(), "big")]["text"] for row in np.asarray(m.keys)[0][:n]]  # full 128-bit keys


print("=== Connector docs: insert, update, delete, permissions ===")
upsert_document("drive:plan", 1, ["Q3 plan: launch in Paris", "Q3 budget is 2M"], {"all"})
upsert_document("sp:hr-policy", 1, ["Remote work: 2 days a week"], {"hr"})
print("v1, everyone   :", search("Q3 plan: launch in Paris", {"all"}))
upsert_document("drive:plan", 2, ["Q3 plan: launch in Berlin", "Q3 budget is 3M"], {"all"})
print("after edit (v2):", search("Q3 plan: launch in Paris", {"all"}))
print("hr policy, all :", search("Remote work: 2 days a week", {"all"}))
print("hr policy, hr  :", search("Remote work: 2 days a week", {"hr"}))
delete_document("drive:plan")
print("after delete   :", search("Q3 plan: launch in Berlin", {"all"}))
dead = sum(1 for m in chunks.values() if live_version.get(m["doc"]) != m["version"])
print(f"graph holds {len(index)} chunks, {dead} of them dead -> rebuild when the dead share grows")


def rebuild():
    """Compaction: a fresh index from the live chunks; swap the handle when it is ready."""
    fresh = DenseIndex.init_ram(D, DenseMetric.ANGULAR, Scalar.BF16)
    live = [k for k, m in chunks.items() if live_version.get(m["doc"]) == m["version"]]
    if live:
        fresh.on(pool).insert([Key(k) for k in live], np.stack([embed(chunks[k]["text"]) for k in live]))
        fresh.on(pool).refine()
    return fresh


index = rebuild()
print("after rebuild  : graph holds", len(index), "chunk(s)")

print("\n=== People search: fuzzy names in USearch, hierarchy in the metadata store ===")
people = {1: ("Adam Smith", "B", None), 2: ("John Doe", "B", 1), 3: ("Jon Park", "B", 1),
          4: ("John Doe", "A", 9), 5: ("Johanna Lee", "B", 2), 9: ("Adam Kim", "A", None)}
names = SequenceIndex.init_ram(SequenceMetric.LEVENSHTEIN_UTF8)
# Each name token is its own entry under the person's key (several entries per key are allowed),
# so "adam" matches "Adam Smith" exactly and "jon" is one edit from "John".
tokens = [(pid, t) for pid, (n, _, _) in people.items() for t in n.lower().split()]
names.insert([pid for pid, _ in tokens], [t for _, t in tokens])


def find(name, k=12, admit=None):
    m = names.search([name.lower()], k, Arena(), **({"predicate": admit} if admit else {}))
    n = int(np.asarray(m.counts)[0])
    ids = keys_to_integers(np.asarray(m.keys)[0][:n]).tolist()
    best = {}
    for pid, d in zip(ids, np.asarray(m.distances)[0][:n].tolist()):
        best[pid] = min(d, best.get(pid, d))  # a person's closest name token
    return sorted(best.items(), key=lambda item: item[1])


# "find john who directly reports to Adam in org B"
managers = [pid for pid, d in find("adam") if d <= 2 and people[pid][1] == "B"]
print("Adam in org B ->", [(m, people[m][0]) for m in managers])
reports = {pid for pid, (_, org, boss) in people.items() if boss in managers}
hits = find("john", admit=lambda key: int(key) in reports)
print("john reporting to them ->", [(pid, people[pid][0], f"edit distance {d:.0f}") for pid, d in hits if d <= 2])
