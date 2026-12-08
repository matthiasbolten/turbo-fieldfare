"""Independent n-gram hash for Qwen4 PLE (docs/QWEN4_PLAN.md, section 2.3).

Pure Python so it can be compared with the Transformers reference and later
ported to Swift. Token ids are hashed with signed 64-bit wraparound, as in
torch int64.
"""
MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
PRIME_1 = 10007


def _s64(v):
    v &= MASK64
    return v - (1 << 64) if v >> 63 else v


def splitmix64(v):
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK64
    return (v ^ (v >> 31)) & MASK64


def multipliers(vocab_size, ngram_size, ple_layer_index=0, seed=1234):
    half = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
    base = seed + PRIME_1 * ple_layer_index
    return [2 * (splitmix64((base + GAMMA * (i + 1)) & MASK64) % half) + 1 for i in range(ngram_size)]


def _is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def head_sizes(base, heads, ple_layer_index=0):
    """Table k has the (global k + 1)-th prime after base - 1 as row count."""
    sizes, p = [], base - 1
    for _ in range(ple_layer_index * heads):
        p += 1
        while not _is_prime(p):
            p += 1
    for _ in range(heads):
        p += 1
        while not _is_prime(p):
            p += 1
        sizes.append(p)
    return sizes


def table_rows(ids, mults, sizes, heads_per_ngram, eos, ngram_size=3):
    """Per position, the row in each table (tables of 2-grams first).

    The token s steps back counts only if no EOS lies strictly between it and
    the current token; otherwise EOS stands in. Before the start, EOS too.
    """
    out = []
    for t in range(len(ids)):
        toks = [ids[t]]
        for s in range(1, ngram_size):
            src = t - s
            ok = src >= 0 and all(ids[u] != eos for u in range(src + 1, t))
            toks.append(ids[src] if ok else eos)
        mixed = _s64(toks[0] * mults[0])
        rows = []
        for n in range(2, ngram_size + 1):
            mixed = _s64(mixed ^ _s64(toks[n - 1] * mults[n - 1]))
            lo = (n - 2) * heads_per_ngram
            rows += [mixed % sizes[h] for h in range(lo, lo + heads_per_ngram)]  # non-negative, like torch.remainder
        out.append(rows)
    return out
