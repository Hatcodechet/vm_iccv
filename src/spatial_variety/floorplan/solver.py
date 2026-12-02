"""Lay out a room program (names, types, areas, connections, windows) as rectangles.

Qwen states what the home needs; this finds where the rooms go. The building is one rectangle cut
again and again in two (a slicing floor plan): each cut splits the rectangle in proportion to the
areas on its two sides. A slicing plan is written as a Polish expression (rooms and cuts in postfix,
"a b V" = a left of b, "a b H" = a below b) and improved by simulated annealing: swap two rooms,
flip a cut, or move a cut, and keep changes that lower the score (worse ones, early on, too).
The score asks, in order of weight, that:
- rooms that connect share a wall long enough for their door, or for an open wall,
- the entrance room and rooms that want windows reach an outside wall,
- rooms are not too narrow or too elongated (halls and corridors may be long and thin).
Cuts share their coordinate, so neighbouring rooms touch exactly.
"""

import math
import random

SNAP = 0.05


def _q(v: float) -> float:
    return round(round(v / SNAP) * SNAP, 3)


def _rects(expr, areas, W, H) -> dict[str, tuple]:
    """Rectangles of a postfix slicing expression in the building rectangle (0,0)-(W,H)."""
    stack = []
    for tok in expr:
        if tok in ("V", "H"):
            b, a = stack.pop(), stack.pop()
            stack.append((tok, a, b, a[-1] + b[-1]))
        else:
            stack.append((tok, areas[tok]))
    out = {}

    def place(node, x0, y0, x1, y1):
        if len(node) == 2:
            out[node[0]] = (x0, y0, x1, y1)
            return
        op, a, b, total = node
        share = a[-1] / total
        if op == "V":
            xm = _q(x0 + (x1 - x0) * share)
            place(a, x0, y0, xm, y1)
            place(b, xm, y0, x1, y1)
        else:
            ym = _q(y0 + (y1 - y0) * share)
            place(a, x0, y0, x1, ym)
            place(b, x0, ym, x1, y1)

    place(stack[0], 0.0, 0.0, W, H)
    return out


def _valid(expr) -> bool:
    depth = 0
    for tok in expr:
        depth += -1 if tok in ("V", "H") else 1
        if depth < 1:
            return False
    return depth == 1


def shared(a, b) -> float:
    """Length of wall two rectangles share."""
    if abs(a[2] - b[0]) < 1e-6 or abs(b[2] - a[0]) < 1e-6:
        return max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    if abs(a[3] - b[1]) < 1e-6 or abs(b[3] - a[1]) < 1e-6:
        return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    return 0.0


def outside_sides(r, W, H) -> dict[str, float]:
    """Outside wall length of a rectangle on each side of the building rectangle (0,0)-(W,H)."""
    out = {}
    if abs(r[0]) < 1e-6:
        out["west"] = r[3] - r[1]
    if abs(r[2] - W) < 1e-6:
        out["east"] = r[3] - r[1]
    if abs(r[1]) < 1e-6:
        out["south"] = r[2] - r[0]
    if abs(r[3] - H) < 1e-6:
        out["north"] = r[2] - r[0]
    return out


def _score(rects, prog, W, H, door_w, entrance_w, window_w, min_side, halls, door_widths=None) -> tuple[float, list[str]]:
    pen, notes = 0.0, []
    wide = door_widths or {}  # room name -> doorway width its doors need, where wider than door_w
    types = {r["name"]: r["room_type"] for r in prog["rooms"]}
    for c in prog["connections"]:
        a, b = c["rooms"]
        if b == "outside":
            need, have = max(entrance_w, wide.get(a, 0)) + 0.3, max(outside_sides(rects[a], W, H).values(), default=0)
            what = f"{a} needs an outside wall for the entrance"
        else:
            need = 1.5 if c.get("kind") == "open" else max(door_w, wide.get(a, 0), wide.get(b, 0)) + 0.3
            have, what = shared(rects[a], rects[b]), f"{a} and {b} need a shared wall"
        if have < need - 1e-6:
            pen += 10 + 4 * (need - have)
            notes.append(what)
    for name in prog.get("windows", []):
        if max(outside_sides(rects[name], W, H).values(), default=0) < window_w + 0.3 - 1e-6:
            pen += 4
            notes.append(f"{name} has no outside wall for its window")
    for name, (x0, y0, x1, y1) in rects.items():
        lo, hi = sorted((x1 - x0, y1 - y0))
        kind = types[name]
        if lo < min_side.get(kind, 1.0) - 1e-6:
            pen += 6 + 6 * (min_side.get(kind, 1.0) - lo)
            notes.append(f"{name} is only {lo:.1f} m wide")
        ratio = hi / max(lo, 1e-6)
        limit = 8.0 if kind in halls else 2.0
        if ratio > limit:
            pen += (ratio - limit) ** 2
    return pen, notes


def solve(prog: dict, door_w=0.9, entrance_w=1.0, window_w=1.2, steps=20000, restarts=6, seed=0, *,
          min_side: dict[str, float], halls: frozenset[str], door_widths: dict[str, float] | None = None):
    """(rects by room name, building width, depth, penalty, unmet notes) of the best layout found.
    `door_widths`: room name -> doorway width (with jambs) of its doors, for rooms wider than `door_w`."""
    rng = random.Random(seed)
    areas = {r["name"]: float(r["area_m2"]) for r in prog["rooms"]}
    names, total = list(areas), sum(areas.values())

    def size(aspect):
        W = _q((total * aspect) ** 0.5)
        return W, _q(total / W)

    def cost(expr, aspect):
        W, H = size(aspect)
        rects = _rects(expr, areas, W, H)
        pen, notes = _score(rects, prog, W, H, door_w, entrance_w, window_w, min_side, halls, door_widths)
        return pen, (rects, W, H, pen, notes)

    best = None
    for _ in range(restarts):
        order = names[:]
        rng.shuffle(order)
        expr = [order[0]]
        for n in order[1:]:
            expr += [n, rng.choice("VH")]
        aspect = rng.uniform(0.6, 1.7)
        cur, res = cost(expr, aspect)
        if best is None or cur < best[3]:
            best = res
        for step in range(steps):
            temp = 20.0 * (0.002 / 20.0) ** (step / steps)
            new, new_aspect = expr[:], aspect
            move = rng.random()
            ops = [i for i, t in enumerate(new) if t in ("V", "H")]
            if move < 0.4 and len(names) > 1:
                i, j = rng.sample([k for k, t in enumerate(new) if t not in ("V", "H")], 2)
                new[i], new[j] = new[j], new[i]
            elif move < 0.65 and ops:
                i = rng.choice(ops)
                new[i] = "H" if new[i] == "V" else "V"
            elif move < 0.9 and len(new) > 2:
                i = rng.randrange(len(new) - 1)
                if (new[i] in ("V", "H")) == (new[i + 1] in ("V", "H")):
                    continue
                new[i], new[i + 1] = new[i + 1], new[i]
                if not _valid(new):
                    continue
            else:
                new_aspect = min(1.8, max(0.55, aspect * rng.uniform(0.85, 1.18)))
            c, r = cost(new, new_aspect)
            if c <= cur or rng.random() < math.exp((cur - c) / temp):
                expr, aspect, cur = new, new_aspect, c
                if c < best[3]:
                    best = r
                    if c == 0:
                        return best
    return best
