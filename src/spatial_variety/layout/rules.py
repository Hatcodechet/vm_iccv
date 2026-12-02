"""Placement rules per kind of object, from configs/placement_rules.yaml.

A kind is a catalog category, or a named subset of one or more categories picked by words in the
description and by mount (`coffee_table` = table + "coffee"; `counter` = floor kitchen cabinets).
A rule for a kind has up to three parts, applied by the engine on every placement:

- hard:   relations every position must meet (score >= MET), each against any object of the target
          kind in the same space. If the target is missing ("place a sofa first") or no free spot
          meets them, the placement is refused. Hard targets therefore also fix the order.
- prefer: options in order of preference, each a list of relations. The engine takes the best spot
          meeting option 1; failing that option 2, ...; failing all, the best spot meeting the hard
          rules. Options whose target is not placed yet are skipped.
- hard_if_present: like hard, but only when the target kind is in the space; without one the
          object goes anywhere legal (a mirror above the vanity in a bathroom, free in a bedroom).
- on:     the kinds the object may stand on (place_on_object only; never on the floor).
- holds:  the kinds that may be put on this object (a bed holds only pillows); others are refused.
- same_model: every object of the kind in one zone is the same model (the chairs round a table).
- spacing_m: on a wall, at least this far from any other wall object of the same kind (lamps, pictures
          spread over the walls instead of bunching up).
- per_zone: at most this many of the kind in one zone (one ceiling lamp each for the kitchen and the
          living room of an open space).

Relations the agent states itself still count, as before: they rank the positions.
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from spatial_variety.core.models import CatalogEntry, Relation


@dataclass(frozen=True)
class Kind:
    name: str
    categories: tuple[str, ...]
    keywords: tuple[str, ...] = ()
    mount: str | None = None

    @property
    def specific(self) -> bool:
        return bool(self.keywords or self.mount or self.categories != (self.name,))

    def matches(self, entry: CatalogEntry) -> bool:
        if entry.category not in self.categories:
            return False
        if self.mount and entry.mount != self.mount:
            return False
        text = f"{entry.description} {entry.id.rsplit('/', 1)[-1]}".lower()
        return not self.keywords or any(k in text for k in self.keywords)


@dataclass
class Rule:
    kind: str
    hard: list[Relation] = field(default_factory=list)
    prefer: list[list[Relation]] = field(default_factory=list)
    on: list[str] = field(default_factory=list)
    hard_if_present: list[Relation] = field(default_factory=list)
    holds: list[str] = field(default_factory=list)
    top_m: float | None = None  # on a wall: height of the top above the floor (a wall-hung vanity)
    same_model: bool = False  # every object of this kind in a zone is the same model (dining chairs)
    spacing_m: float | None = None  # on a wall: at least this far from other wall objects of the kind
    per_zone: int | None = None  # at most this many of the kind in one zone


def _relation(r) -> Relation:
    return Relation.model_validate(r if isinstance(r, dict) else {"kind": r})


def rel_text(r: Relation) -> str:
    return r.kind + (f" {r.target}" if r.target else "")


class Rules:
    def __init__(self, kinds: dict[str, Kind], rules: dict[str, Rule]):
        self.kinds, self.rules = kinds, rules
        # Specific kinds first, so a coffee table gets the coffee_table rule, not the table rule.
        self._order = sorted(rules, key=lambda k: not self.kind(k).specific)

    @classmethod
    def from_dict(cls, data: dict) -> "Rules":
        kinds = {}
        for name, k in (data.get("kinds") or {}).items():
            cats = k.get("category", name)
            words = k.get("keyword") or []
            kinds[name] = Kind(name, tuple([cats] if isinstance(cats, str) else cats),
                               tuple(w.lower() for w in ([words] if isinstance(words, str) else words)),
                               k.get("mount"))
        rules = {}
        for name, r in (data.get("rules") or {}).items():
            r = r or {}
            rules[name] = Rule(name, [_relation(x) for x in r.get("hard") or []],
                               [[_relation(x) for x in opt] for opt in r.get("prefer") or []],
                               list(r.get("on") or r.get(True) or []),
                               [_relation(x) for x in r.get("hard_if_present") or []],  # YAML 1.1 reads a bare `on:` as true
                               list(r.get("holds") or []), r.get("top_m"), bool(r.get("same_model")),
                               r.get("spacing_m"), r.get("per_zone"))
        return cls(kinds, rules)

    @classmethod
    def load(cls, path: str | Path) -> "Rules":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    def kind(self, name: str) -> Kind:
        return self.kinds.get(name) or Kind(name, (name,))

    def is_kind(self, entry: CatalogEntry | None, name: str) -> bool:
        return entry is not None and self.kind(name).matches(entry)

    def rule_for(self, entry: CatalogEntry) -> Rule | None:
        return next((self.rules[k] for k in self._order if self.kind(k).matches(entry)), None)

    def may_hold(self, parent: CatalogEntry | None, child: CatalogEntry) -> list[str]:
        """[] if `child` may go on `parent`, else the kinds the parent holds."""
        rule = self.rule_for(parent) if parent else None
        if rule and rule.holds and not any(self.kind(k).matches(child) for k in rule.holds):
            return rule.holds
        return []

    def describe(self, categories: list[str] | None = None) -> list[str]:
        """One line per rule whose kind falls in `categories` (all if None), for the agent to read."""
        lines = []
        for name in self._order:
            kind, rule = self.kind(name), self.rules[name]
            if categories is not None and not set(kind.categories) & set(categories):
                continue
            what = name if not kind.specific else \
                f"{name} ({'/'.join(kind.categories)}" + (f" '{'/'.join(kind.keywords)}'" if kind.keywords else "") + \
                (f", {kind.mount}" if kind.mount else "") + ")"
            parts = []
            if rule.on:
                parts.append("only on " + " or ".join(rule.on))
            if rule.holds:
                parts.append("holds only " + " or ".join(rule.holds))
            if rule.same_model:
                parts.append("all of one model in a zone")
            if rule.top_m is not None:
                parts.append(f"on a wall, top at {rule.top_m:.2f} m")
            if rule.per_zone is not None:
                parts.append(f"at most {rule.per_zone} in a zone")
            if rule.spacing_m is not None:
                parts.append(f"on a wall, at least {rule.spacing_m:.2f} m from another {name}")
            if rule.hard:
                parts.append("must be " + " and ".join(rel_text(r) for r in rule.hard))
            if rule.hard_if_present:
                parts.append("if there is one, must be " + " and ".join(rel_text(r) for r in rule.hard_if_present))
            if rule.prefer:
                parts.append("prefers " + ", else ".join(" + ".join(rel_text(r) for r in o) for o in rule.prefer))
            lines.append(f"{what}: {'; '.join(parts)}")
        return lines


def load_rules(config: dict) -> Rules | None:
    """The rules named by `layout.rules_file` in the config, or None when unset."""
    from spatial_variety.core.config import resolve

    name = (config.get("layout") or {}).get("rules_file")
    return Rules.load(resolve(name)) if name else None
