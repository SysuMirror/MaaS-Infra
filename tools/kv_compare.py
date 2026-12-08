import json, sys
def load(p): return json.load(open(p))
def diff_ratio(a, b):
    if a == b: return 0.0
    # cheap char-level divergence: 1 - longest-common-prefix-ish overlap via difflib
    import difflib
    return 1.0 - difflib.SequenceMatcher(None, a, b).ratio()
A, B = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(A) & set(B))
ndiff = sum(1 for k in keys if A[k] != B[k])
avg = sum(diff_ratio(A[k], B[k]) for k in keys) / max(1, len(keys))
print(f"{sys.argv[1]} vs {sys.argv[2]}: {ndiff}/{len(keys)} replies differ, avg char-divergence {avg:.4f}")
