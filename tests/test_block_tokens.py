"""Checks of block_tokens.py against brute-force reference implementations on hand-made and random grids.

Run from the repo root:  python tests/test_block_tokens.py
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning.geometry.block_tokens import (block_labels, merge_boxes,  # noqa: E402
                                                        partition_mask, surface_tokens, tokenize, unknown_scope)
from volumetric_reasoning.geometry.labels import FREE, OCCUPIED, UNKNOWN  # noqa: E402

rng = np.random.default_rng(0)


def random_state(shape, p=(0.4, 0.5, 0.1)):
    """Random voxel grid of UNKNOWN / FREE / OCCUPIED with probabilities p."""
    return rng.choice(np.array([UNKNOWN, FREE, OCCUPIED], np.uint8), size=shape, p=p)


def blocky_state(nblocks, B):
    """Random grid where each block is mostly free, mostly unknown, or has an occupied voxel (all token types
    appear); voxel-level noise inside the blocks."""
    kind = rng.choice(3, size=nblocks, p=(0.4, 0.4, 0.2))
    p_free = np.where(kind == 0, 0.9, 0.1).repeat(B, 0).repeat(B, 1).repeat(B, 2)
    st = np.where(rng.random(p_free.shape) < p_free, FREE, UNKNOWN).astype(np.uint8)
    for blk in np.argwhere(kind == 2):
        st[tuple(blk * B + rng.integers(0, B, 3))] = OCCUPIED
    return st


def ref_block_labels(state, B):
    """Per block, one loop at a time: any occupied -> OCCUPIED; else majority of free vs unknown (tie -> FREE);
    voxels outside the grid count as UNKNOWN."""
    nb = [-(-s // B) for s in state.shape]
    lab = np.zeros(nb, np.uint8)
    mixed = np.zeros(nb, bool)
    for b in product(*map(range, nb)):
        cells = [state[x, y, z] if x < state.shape[0] and y < state.shape[1] and z < state.shape[2] else UNKNOWN
                 for x, y, z in product(*[range(k * B, (k + 1) * B) for k in b])]
        cells = np.array(cells)
        nf, nu = (cells == FREE).sum(), (cells == UNKNOWN).sum()
        lab[b] = OCCUPIED if (cells == OCCUPIED).any() else (FREE if nf >= nu else UNKNOWN)
        mixed[b] = not (cells == OCCUPIED).any() and nf > 0 and nu > 0
    return lab, mixed


def check_partition(mask, start, stop, cap=None):
    """Boxes lie in the grid, are disjoint, cover exactly the mask, and respect the cap."""
    cover = np.zeros(mask.shape, np.int64)
    for a, b in zip(start, stop):
        assert (a >= 0).all() and (b <= np.array(mask.shape)).all() and (b > a).all(), (a, b)
        if cap is not None:
            assert ((b - a) <= cap).all(), (a, b, cap)
        cover[a[0]:b[0], a[1]:b[1], a[2]:b[2]] += 1
    assert cover.max() <= 1, "overlapping boxes"
    assert ((cover == 1) == mask).all(), "boxes do not cover exactly the mask"


# 1. block labels: hand-made blocks (B = 2) and random grids vs. the reference, incl. shapes not divisible by B
s = np.full((2, 2, 8), UNKNOWN, np.uint8)
s[:, :, 0:2] = FREE                                   # block 0: all free
s[0, 0, 3] = OCCUPIED                                 # block 1: one occupied voxel, rest unknown
s[:, :, 4:6] = FREE
s[0, 0, 4] = UNKNOWN                                  # block 2: 7 free, 1 unknown
s[:, 0, 6:8] = FREE                                   # block 3: 4 free, 4 unknown (tie)
lab, mixed = block_labels(s, 2)
assert lab[0, 0].tolist() == [FREE, OCCUPIED, FREE, FREE], lab[0, 0]
assert mixed[0, 0].tolist() == [False, False, True, True]
for shape, B in [((9, 7, 5), 2), ((16, 16, 16), 8), ((17, 9, 3), 4)]:
    st = random_state(shape, p=(0.45, 0.5, 0.05))
    lab, mixed = block_labels(st, B)
    rl, rm = ref_block_labels(st, B)
    assert (lab == rl).all() and (mixed == rm).all(), shape
print("1. block labels: hand-made cases (any occupied, all free, majority, tie -> free) and random grids match")

# 2. surface tokens: one per block with an occupied voxel, position = mean of its occupied voxel centres
st = random_state((20, 13, 11), p=(0.5, 0.45, 0.05))
origin, h, B = np.array([-1.0, 0.5, 2.0]), 0.02, 4
keys, pos, counts = surface_tokens(st, B, origin, h)
ref = {}
for v in np.argwhere(st == OCCUPIED):
    ref.setdefault(tuple(v // B), []).append(origin + (v + 0.5) * h)
assert sorted(map(tuple, keys.tolist())) == sorted(ref)
for k, p, c in zip(map(tuple, keys.tolist()), pos, counts):
    assert np.allclose(p, np.mean(ref[k], 0)) and c == len(ref[k])
    assert ((p >= origin + np.array(k) * B * h) & (p < origin + (np.array(k) + 1) * B * h)).all()
print(f"2. surface tokens: {len(keys)} tokens, positions = mean occupied voxel centre, inside their block")

# 3. box merging: exact disjoint cover of random masks, with and without a size cap, every growth order;
#    merge_boxes returns the fewest boxes over the 6 orders
for trial in range(40):
    shape = tuple(rng.integers(1, 9, 3))
    density = rng.choice([0.3, 0.7, 0.95])
    mask = rng.random(shape) < density
    cap = [None, 1, 2, 3][trial % 4]
    for order in [(0, 1, 2), (2, 1, 0), (1, 2, 0)]:
        a, b = partition_mask(mask, order, None if cap is None else (cap,) * 3)
        check_partition(mask, a, b, cap)
    a, b = merge_boxes(mask, cap)
    check_partition(mask, a, b, cap)
    from itertools import permutations
    best = min(len(partition_mask(mask, o, None if cap is None else (cap,) * 3)[0]) for o in permutations(range(3)))
    assert len(a) == best
full = np.ones((5, 4, 3), bool)
a, b = merge_boxes(full)
assert len(a) == 1 and a.tolist() == [[0, 0, 0]] and b.tolist() == [[5, 4, 3]]
a, b = merge_boxes(full, 2)
check_partition(full, a, b, 2)
assert len(a) == 3 * 2 * 2
a, b = merge_boxes(np.zeros((3, 3, 3), bool))
assert len(a) == 0
print("3. box merging: 40 random masks x 4 orders: exact disjoint cover, cap respected, fewest boxes; full / empty")

# 4. unknown scopes vs. brute force
lab = random_state((10, 9, 6), p=(0.5, 0.4, 0.1))
assert (unknown_scope(lab, "all") == (lab == UNKNOWN)).all()
fr = unknown_scope(lab, "frontier")
for c in product(*map(range, lab.shape)):
    nb = lab[max(c[0] - 1, 0):c[0] + 2, max(c[1] - 1, 0):c[1] + 2, max(c[2] - 1, 0):c[2] + 2]
    assert fr[c] == (lab[c] == UNKNOWN and (nb == FREE).any()), c
# room: free space of a 'room' (x, y 2..7, z 1..3) with an unknown hole inside and unknown outside
room = np.full((10, 10, 6), UNKNOWN, np.uint8)
room[2:8, 2:8, 1:4] = FREE
room[4:6, 4:6, 1:4] = UNKNOWN                         # unseen region inside the room, up to the top layer
rs = unknown_scope(room, "room")
assert rs[4:6, 4:6, 1:4].all()                        # inside the floor plan, between the free layers
assert not rs[0].any() and not rs[:, 0].any()         # outside the floor plan
assert not rs[:, :, 0].any() and not rs[:, :, 4:].any()   # below / above the free layers
assert rs.sum() == 2 * 2 * 3
print("4. unknown scopes: all / frontier match brute force; room keeps the unseen region inside the room only")

# 5. tokenize: surface tokens = blocks with an occupied voxel; boxes partition exactly the FREE blocks and the
#    scoped UNKNOWN blocks; centres and sizes in meters
st = blocky_state((6, 5, 3), 8)
tok, lab = tokenize(st, 8, origin, 0.02, cap_m=0.48, unknown="all")
ext = 0.16
assert (lab == block_labels(st, 8)[0]).all()
assert sorted(map(tuple, tok.surface_block.tolist())) == sorted(map(tuple, np.argwhere(lab == OCCUPIED).tolist()))
for t, m in [(FREE, lab == FREE), (UNKNOWN, unknown_scope(lab, "all"))]:
    sel = tok.box_type == t
    check_partition(m, tok.box_start[sel], tok.box_stop[sel], cap=3)
assert np.allclose(tok.box_center, origin + (tok.box_start + tok.box_stop) / 2 * ext)
assert np.allclose(tok.box_size, (tok.box_stop - tok.box_start) * ext) and (tok.box_size <= 0.48 + 1e-9).all()
c = tok.counts()
assert min(c["surface"], c["free"], c["unknown"]) >= 5, c
assert c["surface_both"] == c["surface"] + c["free"] + c["unknown"] == len(tok.surface_position) + len(tok.box_type)
print(f"5. tokenize: {c['surface']} surface + {c['free']} free + {c['unknown']} unknown tokens, all consistent")

print("All block-token checks passed.")
