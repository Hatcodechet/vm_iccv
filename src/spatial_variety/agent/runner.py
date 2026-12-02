"""The agent loop: plan, independent check, then per space furnish, equip and decorate, then review.

Each stage starts a fresh conversation, so a 32k context is enough; the state lives in the Toolbox,
not in the messages. Every turn forces a tool call, and the stage ends when its finish tool succeeds
or its turn budget runs out.

Spaces are furnished one by one: a closed room (bedroom, bathroom) is a session of its own, an open
space with several zones (kitchen and living room) is one session that sees all of them. Each space
gets three sessions, each with its own turns, so trouble in one does not starve the next: furnish
(floor furniture only, all of it first), equip (the working items on that furniture or on the walls:
a stove, a range hood, a TV, a mirror) and decorate (small items, wall decor, curtains). After
furnish, the engine places again what went in before the furniture it prefers to relate to
(layout/rearrange.py).
"""

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from spatial_variety.agent.llm import ChatModel
from spatial_variety.agent.tools import Toolbox, describe_args
from spatial_variety.agent.trace import Trace
from spatial_variety.layout.rearrange import rearrange

PROMPTS = Path(__file__).parent / "prompts"
STUCK_TURNS = 5  # turns in a row whose every call a loop guard refused: the stage ends
MAX_HISTORY_CHARS = 60000  # about 15k tokens of history; older turns are dropped beyond this


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text()


def with_hints(text: str, hints: str) -> str:
    """A stage prompt with its `{zone_hints}` line filled; without hints the line goes, and so does a
    heading ending in ':' right above it."""
    if hints:
        return text.replace("{zone_hints}", hints)
    return re.sub(r"(?m)(?:\n[^\n]*:\n|^)\{zone_hints\}\n", "", text)


@dataclass
class AgentSettings:
    plan_turns: int = 14
    furnish_turns: int = 20  # per zone of the space: floor furniture
    equip_turns: int = 10  # per zone: what goes on that furniture or on the walls
    decorate_turns: int = 15  # per zone of the space
    review_turns: int = 10
    find_limit: int = 8  # find_objects calls allowed between two placing calls
    try_limit: int = 3  # failed placing calls allowed per object in a stage
    floor_budget: float = 0.45
    seed: int | None = None  # catalog sampling; None picks a new one per run

    @classmethod
    def from_config(cls, config: dict) -> "AgentSettings":
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in config.get("agent", {}).items() if k in known})


@dataclass
class StageLog:
    stage: str
    turns: int = 0
    finished: bool = False
    seconds: float = 0.0
    tool_calls: int = 0
    errors: int = 0
    notes: list[str] = field(default_factory=list)


def _trim(messages: list[dict]) -> list[dict]:
    """Drop the oldest assistant/tool turns once the history is long; keep system and first user."""
    head, body = messages[:2], messages[2:]
    while body and sum(len(str(m.get("content", ""))) for m in body) > MAX_HISTORY_CHARS:
        body.pop(0)
        while body and body[0]["role"] == "tool":  # never start with a tool result
            body.pop(0)
    return head + body


def run_stage(llm: ChatModel, box: Toolbox, stage: str, system: str, user: str, max_turns: int,
              trace: Trace, label: str | None = None) -> StageLog:
    box.begin(stage)
    log = StageLog(stage=label or stage)
    t0 = time.time()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last, repeats, stuck = None, 0, 0
    for _ in range(max_turns):
        log.turns += 1
        reply = llm.chat(_trim(messages), box.tools(), log.stage)
        if not reply.tool_calls:
            messages.append({"role": "assistant", "content": reply.content or ""})
            messages.append({"role": "user", "content": "Call one of the tools."})
            continue
        messages.append({"role": "assistant", "content": reply.content or "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.raw or "{}"}}
            for c in reply.tool_calls]})
        # A model stuck in a loop sends the same turn again and again, only with other objects: the
        # third time in a row nothing runs and it is told to finish.
        sig = [(c.name, json.dumps({k: v for k, v in (c.arguments or {}).items() if k != "object_id"},
                                   sort_keys=True)) for c in reply.tool_calls]
        repeats = repeats + 1 if len(sig) > 1 and sig == last else 0
        last = sig
        done, refused = False, True
        for c in reply.tool_calls:
            if repeats >= 2 and box.stage != "free":
                text, finished = (f"ERROR: this turn repeats your last {repeats} turns call for call, only "
                                  f"with other objects. That is enough of these: do something else, or call "
                                  f"the finish tool."), False
                box.failures += 1
            else:
                text, finished = box.call(c.name, c.arguments)
                refused = refused and box.refused
            log.tool_calls += 1
            log.errors += text.startswith(("ERROR", "FAILED"))
            trace.write("tool", stage=log.stage, name=c.name, args=describe_args(c.arguments), result=text)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": text})
            done = done or finished
        if done:
            log.finished = True
            break
        # Nothing ran for several turns: the model is stuck, and what is placed stays as it is.
        stuck = stuck + 1 if refused and box.stage != "free" else 0
        if stuck >= STUCK_TURNS:
            trace.write("stuck", stage=log.stage, turns=stuck)
            break
    log.seconds = round(time.time() - t0, 1)
    return log


def check_plan(llm: ChatModel, box: Toolbox, trace: Trace) -> list[str]:
    """Ask, zone by zone and without the planner's reasoning, which allowed categories do not belong."""
    removed = []
    for zone in list(box.state.zones.values()):
        if not zone.allowed_categories:
            continue
        tool = {"type": "function", "function": {
            "name": "report_misfits", "description": "Categories that do not belong in this zone.",
            "parameters": {"type": "object", "properties": {
                "misfits": {"type": "array", "items": {"type": "string", "enum": zone.allowed_categories}},
                "reason": {"type": "string"}}, "required": ["misfits"]}}}
        ztype = box.domains.zone_types.get(zone.zone_type or "")
        kind = f"\nZone type: {zone.zone_type}, {ztype.description}" if ztype else ""
        user = f"Zone for: {zone.function}{kind}\nAllowed categories: {', '.join(zone.allowed_categories)}"
        reply = llm.chat([{"role": "system", "content": prompt("check")}, {"role": "user", "content": user}],
                         [tool], "check")
        misfits = set()
        for c in reply.tool_calls:
            if c.name == "report_misfits" and c.arguments:
                misfits |= {m for m in c.arguments.get("misfits", []) if m in zone.allowed_categories}
        if misfits:
            zone.allowed_categories = [c for c in zone.allowed_categories if c not in misfits]
            zone.required_categories = [c for c in zone.required_categories if c not in misfits]
            removed += [f"{zone.id}: {m}" for m in sorted(misfits)]
        trace.write("check", zone=zone.id, misfits=sorted(misfits))
    return removed


def generate(llm: ChatModel, box: Toolbox, request: str, settings: AgentSettings, trace: Trace) -> dict:
    state = box.state
    t0 = time.time()
    logs = []
    plan_user = (f"Request: {request}\n\n{box.specs['get_scene'].run({})}\n\n"
                 f"Catalog categories (name (count)):\n{state.catalog.categories_text()}")
    plan_system = prompt("plan").replace("{zone_types}", box.domains.plan_text())
    logs.append(run_stage(llm, box, "plan", plan_system, plan_user, settings.plan_turns, trace))
    removed = check_plan(llm, box, trace) if state.zones else []
    spaces: dict[str, list[str]] = {}
    for z in state.zones.values():
        spaces.setdefault(z.space, []).append(z.id)
    for zones in spaces.values():
        name = "+".join(zones)
        for stage, turns in (("furnish", settings.furnish_turns), ("equip", settings.equip_turns),
                             ("decorate", settings.decorate_turns)):
            box.begin(stage, zones)
            user = f"Request: {request}\n\n{box.session_text()}"
            hints = box.domains.session_hints(stage, [state.zones[z].zone_type for z in zones])
            logs.append(run_stage(llm, box, stage, with_hints(prompt(stage), hints), user, turns * len(zones), trace,
                                  label=f"{stage}:{name}"))
            if stage == "furnish":  # the order of placing should not matter: what went in too early goes again
                moved = rearrange(state, zones)
                if moved:
                    trace.write("rearrange", stage=f"furnish:{name}", moved=moved)
    box.begin("review", [])
    issues = box.specs["check_layout"].run({})
    if issues != "no issues":
        user = f"Request: {request}\n\nZones:\n{box.zones_text()}\n\nProblems:\n{issues}"
        logs.append(run_stage(llm, box, "review", prompt("review"), user, settings.review_turns, trace))
    return {
        "request": request,
        "seconds": round(time.time() - t0, 1),
        "zones": [z.model_dump() for z in state.zones.values()],
        "plan_check_removed": removed,
        "placements": len(state.placements),
        "stages": [vars(s) for s in logs],
        "failed_tool_calls": box.failures,
    }
