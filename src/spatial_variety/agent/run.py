"""Furnish one empty scene with the LLM agent and write the layout.

Writes into the run folder:
    layout.json         zones and placements (export turns this into USD)
    map.png             top-down picture: zones, objects, kept-clear floor
    logs/trace.jsonl    every model call and tool result
and returns the agent report (stages, timings, checks still failing).
"""

from pathlib import Path

from spatial_variety.agent.runner import AgentSettings, generate
from spatial_variety.agent.tools import Toolbox
from spatial_variety.agent.trace import Trace
from spatial_variety.core.domains import load_domains
from spatial_variety.core.image import write_png
from spatial_variety.layout.checks import check_layout
from spatial_variety.layout.render import layout_map
from spatial_variety.layout.state import LayoutSettings, LayoutState


def layout_settings(config: dict) -> LayoutSettings:
    known = LayoutSettings.__dataclass_fields__
    return LayoutSettings(**{k: v for k, v in config.get("layout", {}).items() if k in known})


def furnish(config: dict, state: LayoutState, request: str, out: Path, llm) -> dict:
    trace = Trace(out / "logs" / "trace.jsonl")
    if hasattr(llm, "trace"):
        llm.trace = trace
    settings = AgentSettings.from_config(config)
    box = Toolbox(state, settings.floor_budget, settings.seed, settings.find_limit, settings.try_limit,
                  load_domains(config))
    report = generate(llm, box, request, settings, trace)
    report["seed"] = box.seed
    report["issues"] = check_layout(state)
    (out / "layout.json").write_text(state.layout().model_dump_json(indent=1))
    write_png(out / "map.png", layout_map(state))
    errors = sum(i["severity"] == "error" for i in report["issues"])
    print(f"[furnish] {len(state.zones)} zones, {len(state.placements)} objects, {errors} errors, "
          f"{report['seconds']} s", flush=True)
    return report
