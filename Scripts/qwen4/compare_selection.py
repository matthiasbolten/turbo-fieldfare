"""Overlap of the QSA indexer's selected blocks on the real model.

    python -I compare_selection.py <reference.json> <other.json> [...]

Inputs come from score_gturbo_mlx.py (reference) and the opt-in test
Qwen4RealModelSelection, or a second mlx-lm run as the rounding baseline.
Prints per attention layer the share of the reference's blocks that the other
side also picked; `chance` is what a random pick of the same size would share.
"""
import json
import sys

RATIO, BLOCKS = 4, 512
reference = json.load(open(sys.argv[1]))
layers = sorted({l for row in reference.values() for l in row}, key=int)


def blocks(positions, position):
    complete = (position + 1) // RATIO
    picked = {p // RATIO for p in positions if p // RATIO < complete}
    tail = [p for p in positions if p // RATIO >= complete]
    if len(positions) != len(picked) * RATIO + len(tail) or tail != list(range(complete * RATIO, position + 1)):
        sys.exit(f"position {position}: not whole blocks plus the query's own partial block")
    return picked


positions = [p for p in sorted(reference, key=int) if (int(p) + 1) // RATIO > BLOCKS]
chance = sum(BLOCKS / ((int(p) + 1) // RATIO) for p in positions) / len(positions)
print(f"{len(positions)} rows from position {positions[0]} to {positions[-1]}, chance {chance * 100:.1f}%")
for path in sys.argv[2:]:
    other, shares = json.load(open(path)), {}
    for layer in layers:
        row = []
        for p in positions:
            a, b = blocks(reference[p][layer], int(p)), blocks(other[p][layer], int(p))
            if len(a) != BLOCKS or len(b) != BLOCKS:
                sys.exit(f"position {p} layer {layer}: {len(a)} and {len(b)} blocks, expected {BLOCKS}")
            row.append(len(a & b) / BLOCKS)
        shares[layer] = row
    everything = [v for row in shares.values() for v in row]
    print(path)
    print("  mean per layer: " + "  ".join(f"{l}:{sum(r) / len(r) * 100:.1f}%" for l, r in shares.items()))
    print(f"  all: mean {sum(everything) / len(everything) * 100:.2f}%, lowest {min(everything) * 100:.1f}%")
