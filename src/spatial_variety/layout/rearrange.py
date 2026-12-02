"""Place again what was placed too early, once a space is furnished.

The engine places greedily, so the order matters: a sofa placed before the TV stand had nothing to
face, and stays where it went. After the furniture of a space is in, each floor object whose rule
prefers an option it misses, while the target of that option was placed after it, is taken out
together with what depends on it (what stands on it, what was placed in relation to it) and placed
again in the original order, with the agent's own relations. The new arrangement is kept only if
that object now meets a better option and nothing is lost or meets less; otherwise all goes back.
"""

import copy

from spatial_variety.layout.placement import place_on_floor, place_on_object, preference_rank
from spatial_variety.layout.state import LayoutError, LayoutState
from spatial_variety.core.models import Placement

MAX_TRIES = 6  # objects tried per space
SPOTS = 3  # spots tried for the object placed again, when what depends on it does not fit
CLOSER = 0.2  # on the same option, this much closer to the first one counts as better (an L to a TV)


def _num(pid: str) -> int:
    return int(pid[1:])


def _floor(state: LayoutState, p: Placement) -> bool:
    return p.parent is None and p.mount == "floor" and state.is_floor_level(p)


def _early(state: LayoutState, p: Placement) -> bool:
    """`p` misses a better preference whose target was placed after it."""
    rank, options, _ = preference_rank(state, p)
    return any(_num(a.target) > _num(p.id) for option in options[:rank] for need in option for a in need
               if a.target in state.placements)


def _dependents(state: LayoutState, pid: str) -> list[str]:
    """Placements that stand on `pid` or were placed in relation to it, and theirs, in id order."""
    out, todo = set(), [pid]
    while todo:
        t = todo.pop()
        for q in state.placements.values():
            if q.id not in out and q.id != pid and (q.parent == t or any(r.target == t for r in q.relations)):
                out.add(q.id)
                todo.append(q.id)
    return sorted(out, key=_num)


def _unmet(p: Placement) -> int:
    return len({r.kind for r in (p.asked if p.asked is not None else p.relations)} - set(p.satisfied))


def _place_again(state: LayoutState, old: Placement, avoid=()) -> Placement | None:
    asked = old.asked if old.asked is not None else old.relations
    try:
        if old.parent:
            r = place_on_object(state, old.object_id, old.parent, asked)
        else:
            r = place_on_floor(state, old.object_id, old.zone, asked, avoid=avoid)
    except LayoutError:
        return None
    if not r.ok:
        return None
    p = state.placements.pop(r.placement.id)
    p.id = old.id  # keep the id: the agent and other placements refer to it
    state.add(p)
    return p


def _rank(state: LayoutState, p: Placement) -> tuple[int, float]:
    """(preference rank, minus how close to the first option): lower is better."""
    if not _floor(state, p):
        return 0, 0.0
    rank, _, close = preference_rank(state, p)
    return rank, -close


def _try(state: LayoutState, pid: str) -> bool:
    """Take `pid` and its dependents out and place them again; keep it only if it is better. When
    what depends on it does not fit, `pid` tries its next best spot, up to SPOTS in all."""
    before = copy.deepcopy(state.placements)
    next_id = state._next_id
    olds = [state.placements[pid], *(state.placements[d] for d in _dependents(state, pid))]
    if any(q.parent is None and not _floor(state, q) for q in olds):
        return False  # a wall object hangs on it (a TV above a stand): left as it is
    ranks = {q.id: _rank(state, q) for q in olds}
    r0, c0 = ranks[pid]
    avoid = []
    for _ in range(SPOTS):
        for q in olds:
            state.placements.pop(q.id, None)
        news = []
        for q in olds:  # in id order: each target is back before what refers to it
            new = _place_again(state, q, avoid if q.id == pid else ())
            if new is None:
                break
            news.append(new)
        if not news:  # no other spot for it at all
            break
        ranks_new = {q.id: _rank(state, q) for q in news}  # the final arrangement, all of it in place
        r1, c1 = ranks_new[pid]
        if not (r1 < r0 or (r1 == r0 and c0 - c1 >= CLOSER)):
            break  # its best spot is no better: the next ones are not either
        # Better: every object back, the first one on a better option, none of the others worse.
        if len(news) == len(olds) and all(ranks_new[q.id] <= (ranks[q.id][0], ranks[q.id][1] + 0.05)
                                          and _unmet(n) <= _unmet(q) for q, n in zip(olds[1:], news[1:])):
            return True
        c = news[0]
        avoid.append(((c.rect_min[0] + c.rect_max[0]) / 2, (c.rect_min[1] + c.rect_max[1]) / 2))
        state.placements = copy.deepcopy(before)
    state.placements = before
    state._next_id = next_id
    return False


def rearrange(state: LayoutState, zones: list[str]) -> list[str]:
    """Place again the objects of `zones` placed too early; returns a line per object moved."""
    moved, tried = [], set()
    while len(tried) < MAX_TRIES:
        cands = [p for p in sorted(state.placements.values(), key=lambda q: _num(q.id))
                 if p.zone in zones and p.id not in tried and _floor(state, p) and _early(state, p)]
        if not cands:
            break
        p = cands[0]
        tried.add(p.id)
        rank = preference_rank(state, p)[0]
        if _try(state, p.id):
            q = state.placements[p.id]
            moved.append(f"{p.id} {p.category} placed again: preference {rank + 1} -> "
                         f"{preference_rank(state, q)[0] + 1}, now at ({(q.rect_min[0] + q.rect_max[0]) / 2:.2f}, "
                         f"{(q.rect_min[1] + q.rect_max[1]) / 2:.2f}) facing {q.front}")
    return moved
