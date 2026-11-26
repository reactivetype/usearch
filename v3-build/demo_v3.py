"""Hands-on tour of USearch v3's new features, each checked against brute force."""

import asyncio, json, os, struct, tempfile, threading, time, uuid
import numpy as np
import usearch
from usearch import (Arena, DenseIndex, DenseMetric, Key, Scalar, Traversal,
                     SequenceIndex, SequenceMetric, ShapesIndex, ShapesMetric,
                     GeospatialIndex)
from usearch.keys import keys_to_integers

OUT = tempfile.mkdtemp(prefix="usearch-demo-")
rng = np.random.default_rng(0)
pool = usearch.Executor.for_ram()


def section(title):
    print(f"\n=== {title} ===")


def clustered(n, d, clusters=64, spread=0.15):
    centers = rng.standard_normal((clusters, d)).astype(np.float32)
    x = centers[rng.integers(0, clusters, n)] + spread * rng.standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def recall_at_1(index, queries, k=10, ef=0):
    approx = index.on(pool).search(queries, k, Arena(), expansion_factor=ef)
    exact = index.on(pool).search(queries, 1, Arena(), traversal=Traversal.SCAN)
    a = np.asarray(approx.keys); e = np.asarray(exact.keys)
    hits = sum(any((a[i, j] == e[i, 0]).all() for j in range(int(approx.counts[i]))) for i in range(len(queries)))
    return hits / len(queries)


print("capabilities:", usearch.capabilities_available())

# ---------------------------------------------------------------------------
section("1. 128-bit keys & several vectors per key")
idx = DenseIndex.init_ram(dimensions=4, metric=DenseMetric.EUCLIDEAN, quantization=Scalar.BF16)
u = uuid.uuid4()
idx.insert([Key(u), Key(u), Key(42)], np.eye(4, dtype=np.float32)[:3])
print("Key(42) renders as", Key(42))
print("count(uuid) =", idx.count(Key(u)), "| count(42) =", idx.count(42), "| len =", len(idx))
print("get(uuid) ->", np.asarray(idx.get(Key(u), Arena())).shape, "(two stored rows)")

# ---------------------------------------------------------------------------
section("2. insert (cheap) -> health -> refine rounds -> recall")
N, D = 20_000, 64
X = clustered(N, D)
Q = clustered(500, D)
g = DenseIndex.init_ram(D, DenseMetric.ANGULAR, Scalar.BF16, connectivity=16)
stats = usearch.DenseTraversalStats()
t = time.perf_counter()
g.on(pool).insert(np.arange(N), X, expansion_factor=16, stats=stats)  # deliberately narrow
print(f"insert {N} @ expansion 16: {time.perf_counter()-t:.2f}s, distances={stats.computed_distances}")
h = g.on(pool).health()
print(f"health: reachable {h.reachable}/{h.audited}, depth_from_root={h.depth_from_root}, "
      f"unreached_islands={h.unreached_islands}, stranded_islands={h.stranded_islands}, "
      f"components={h.components}, unlinked={h.unlinked}, underlinked={h.underlinked}")
print(f"recall@10 (ef=16) before refine: {recall_at_1(g, Q, ef=16):.3f}")
for r in range(6):
    t = time.perf_counter()
    rep = g.on(pool).refine()
    print(f" round {r}: {time.perf_counter()-t:.2f}s verdict={rep.verdict.name} changed={rep.changed} "
          f"islands {rep.islands_found}->{rep.islands_reconnected} reconnected, neighborhoods={rep.neighborhoods}, "
          f"+{rep.added_links}/-{rep.dropped_links} links, reachable after={rep.reachability.reachable}")
    if rep.verdict != usearch.RefineVerdict.IMPROVED:
        break
print(f"recall@10 (ef=16) after refine:  {recall_at_1(g, Q, ef=16):.3f}")
s = usearch.DenseTraversalStats()
g.on(pool).search(Q, 10, Arena(), stats=s)
print("search telemetry:", "visited", s.visited_members, "distances", s.computed_distances, "restarts", s.restarts)
print("describe:", g.describe())

# ---------------------------------------------------------------------------
section("3. search_if: predicate admits, rejected nodes still route")
even = g.on(pool).search(Q[:50], 10, Arena(), predicate=lambda k: int(k) % 100 == 0)  # 1% selectivity
ks = keys_to_integers(np.asarray(even.keys).reshape(-1, 16)).reshape(50, -1)
print("1%-selective filter: rows filled", int(np.sum(even.counts)), "/ 500, all admitted:",
      all(int(k) % 100 == 0 for i in range(50) for k in ks[i, :even.counts[i]]))

# ---------------------------------------------------------------------------
section("4. multiply: graph-selected sparse A x B^T (exact products)")
ip = DenseIndex.init_ram(D, DenseMetric.INNER, Scalar.BF16)
ip.on(pool).insert(np.arange(N), X)
ip.on(pool).refine()
A = Q[:100]
P = ip.on(pool).multiply(A, 0, Arena())
off = np.asarray(P.offsets); cols = keys_to_integers(np.asarray(P.keys)); sc = np.asarray(P.scores)
pairs = off[-1]
dense = A @ X.T
err = np.max(np.abs(sc - np.concatenate([dense[i, cols[off[i]:off[i+1]]] for i in range(len(A))])))
top = sum(np.argmax(dense[i]) in set(cols[off[i]:off[i+1]]) for i in range(len(A)))
print(f"pairs={pairs} of {len(A)*N} dense ({pairs/(len(A)*N):.2%} density), avg {pairs/len(A):.0f} cols/row")
print(f"max |score - exact| = {err:.4f} (bf16 storage), true argmax column present in {top}/{len(A)} rows")

# ---------------------------------------------------------------------------
section("5. maxsim: late interaction (ColBERT-style) over multi-vector documents")
docs, toks, Dt = 2000, 16, 64
T = clustered(docs * toks, Dt, clusters=docs // 4, spread=0.3)
mx = DenseIndex.init_ram(Dt, DenseMetric.INNER, Scalar.BF16, values_per_key=toks)
mx.on(pool).insert(np.repeat(np.arange(docs), toks), T)
qd = rng.integers(0, docs, 20)
qt = 8
qrows = np.concatenate([T[d*toks + rng.choice(toks, qt, replace=False)] + 0.05*rng.standard_normal((qt, Dt)).astype(np.float32) for d in qd])
M = mx.on(pool).maxsim(qrows, qt, 5, Arena())
moff = np.asarray(M.offsets); mk = keys_to_integers(np.asarray(M.keys))
Td = T.reshape(docs, toks, Dt)
exact_best = [int(np.argmax(np.einsum("qd,ntd->qnt", qrows[i*qt:(i+1)*qt], Td).max(2).sum(0))) for i in range(len(qd))]
print("top-1 doc == exact MaxSim top-1:", sum(int(mk[moff[i]]) == exact_best[i] for i in range(len(qd))), "/", len(qd),
      "| == source doc:", sum(int(mk[moff[i]]) == qd[i] for i in range(len(qd))), "/", len(qd))

# ---------------------------------------------------------------------------
section("6. attend: softmax attention folded into the walk")
ctx, Dh, H = 20_000, 64, 4
Kc = clustered(ctx, Dh, clusters=200, spread=0.2) * 4.0  # sharper logits
V = rng.standard_normal((ctx, Dh)).astype(np.float32)
att = DenseIndex.init_ram(Dh, DenseMetric.INNER, Scalar.BF16)
att.on(pool).insert(np.arange(ctx), Kc)
att.on(pool).refine()
Qa = (Kc[rng.integers(0, ctx, 32 * H)] + 0.5 * rng.standard_normal((32 * H, Dh)).astype(np.float32))
Vb = np.asarray(V, dtype=np.float32)
row_of = lambda k: int(k)
for ef in (32, 256):
    carry = np.zeros((len(Qa), 2), np.float32)
    s = usearch.DenseTraversalStats()
    out = np.asarray(att.on(pool).attend(Qa, Vb, row_of, Arena(), head_count=H, expansion_factor=ef,
                                         carry=carry, outputs_dtype=Scalar.F32, values_dtype=Scalar.F32, stats=s), dtype=np.float32)
    logits = (Qa @ Kc.T) / np.sqrt(Dh)
    w = np.exp(logits - logits.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    ref = w @ V
    rel = np.linalg.norm(out - ref, axis=1) / np.linalg.norm(ref, axis=1)
    print(f"ef={ef}: keys scored/query≈{s.computed_distances/(len(Qa)//H):.0f} of {ctx} "
          f"({s.computed_distances/(len(Qa)//H)/ctx:.1%}), median rel. error vs full attention {np.median(rel):.3f}")

# ---------------------------------------------------------------------------
section("7. reshard: cut one index into two graph-local parts, gather back")
src = DenseIndex.init_ram(D, DenseMetric.ANGULAR, Scalar.BF16)
src.on(pool).insert(np.arange(N), X)
left = DenseIndex.init_ram(D, DenseMetric.ANGULAR, Scalar.BF16)
right = DenseIndex.init_ram(D, DenseMetric.ANGULAR, Scalar.BF16)
rep = src.on(pool).reshard([src], [left, right], seed=7)
print(f"cut: src={len(src)} left={len(left)} right={len(right)} verdict={rep.verdict.name}")
rep = left.on(pool).reshard([left, right], [left])
print(f"gather: left={len(left)} right={len(right)} verdict={rep.verdict.name}, recall {recall_at_1(left, Q):.3f}")

# ---------------------------------------------------------------------------
section("8. SafeGraphs checkpoint: save, inspect, load & view")
path = os.path.join(OUT, "demo.safegraphs")
g.on(pool).save(path)
raw = open(path, "rb").read(4096)
hlen = struct.unpack("<Q", raw[8:16])[0]
hdr = json.loads(raw[16:16 + hlen])
print("magic", raw[:8], "size", os.path.getsize(path), "bytes; header keys:", list(hdr))
for name, col in hdr.items():
    if isinstance(col, dict): print(f"  column {name}: {json.dumps(col)[:120]}")
v = DenseIndex.view_ram(path)
print("view_ram len", len(v), "| mutating a view ->", end=" ")
try: v.insert([1], X[:1])
except usearch.Error as e: print(type(e).__name__)
print("view recall", recall_at_1(v, Q))

# ---------------------------------------------------------------------------
section("9. atomic batch visibility under concurrent search")
live = DenseIndex.init_ram(D, DenseMetric.ANGULAR, Scalar.BF16)
seen, stop = set(), threading.Event()
def watcher():
    while not stop.is_set(): seen.add(len(live))
th = threading.Thread(target=watcher); th.start()
for b in range(5): live.on(pool).insert(np.arange(b*2000, (b+1)*2000), X[b*2000:(b+1)*2000])
stop.set(); th.join()
print("sizes a concurrent reader observed:", sorted(seen), "(only whole-batch multiples)")

# ---------------------------------------------------------------------------
section("10. deferred calls with asyncio")
async def two():
    a = g.deferred(pool).search(Q[:10], 5, Arena(pool))
    print("  status right after submit:", a.status.name)
    r = await a
    return r
r = asyncio.run(two())
print("  awaited result counts:", list(r.counts))

# ---------------------------------------------------------------------------
section("11. other modalities")
w = SequenceIndex.init_ram(SequenceMetric.LEVENSHTEIN_UTF8)
words = ["kitten", "sitting", "mitten", "smitten", "bitten", "written", "kitchen", "chicken"]
w.insert(list(range(len(words))), words)
m = w.search(["sittin", "kitchn"], 2, Arena())
for i, q in enumerate(["sittin", "kitchn"]):
    k = keys_to_integers(np.asarray(m.keys)[i][:m.counts[i]])
    print(f"  sequence {q!r} -> {[words[j] for j in k]} distances {list(np.asarray(m.distances)[i][:m.counts[i]])}")

shapes = [rng.random((p, 3), dtype=np.float32) for p in (5, 9, 13, 20)]
th_ = 0.7; R = np.array([[np.cos(th_), -np.sin(th_), 0], [np.sin(th_), np.cos(th_), 0], [0, 0, 1]], np.float32)
sh = ShapesIndex.init_ram(ShapesMetric.HAUSDORFF)
sh.insert([1, 2, 3, 4], shapes)
q = (shapes[2] @ R.T + 5.0)[rng.permutation(13)]  # rotated, shifted, shuffled copy of shape 3
m = sh.search(q, 2, Arena())
print("  shape query (rotated+translated+shuffled #3) ->", keys_to_integers(np.asarray(m.keys)[0][:m.counts[0]]).tolist(),
      np.round(np.asarray(m.distances)[0][:m.counts[0]], 4).tolist())

stops = np.full((4, 11), np.nan)
stops[:, 0] = [48.8566, 48.8656, 52.52, 40.7128]
stops[:, 1] = [2.3522, 2.3522, 13.405, -74.006]
geo = GeospatialIndex.init_ram()
geo.insert([1, 2, 3, 4], stops)
k, _ = geo.within(stops[0], Arena(), metres=2000.0).query(0)
m = geo.search(stops[0:1], 4, Arena())
print("  geo within 2km of Paris:", sorted(keys_to_integers(np.asarray(k)).tolist()),
      "| nearest order:", keys_to_integers(np.asarray(m.keys)[0][:m.counts[0]]).tolist(),
      "chord m:", np.round(np.asarray(m.distances)[0][:m.counts[0]]).tolist())
print("\nDONE")
