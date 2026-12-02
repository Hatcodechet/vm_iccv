"""Spatial Variety commands: `sv run` (everything from one prompt), `sv export`, `sv mcp`."""

import argparse
import os

from spatial_variety.core.config import load_config


def _llm_url(args, config):
    if getattr(args, "llm_url", None):
        config.setdefault("llm", {})["base_url"] = args.llm_url
        os.environ.pop("SV_LLM_URL", None)  # the flag wins over the environment


def _run(args, config):
    from spatial_variety.agent.llm import LLMUnavailable
    from spatial_variety.catalog.assets import AssetsMissing
    from spatial_variety.pipeline import run_all

    _llm_url(args, config)
    if args.assets:
        os.environ["SV_ASSETS"] = args.assets
    try:
        run_all(config, args.prompt, name=args.name, scene=args.scene, rooms=args.rooms,
                settle=not args.no_settle, render=args.render)
    except (LLMUnavailable, AssetsMissing, FileNotFoundError) as e:
        raise SystemExit(f"[run] {e}")


def _export(args, config):
    from spatial_variety.pipeline import export_existing

    if args.isaac:
        config.setdefault("isaac", {})["root"] = args.isaac
    export_existing(config, args.run_dir, settle=not args.no_settle, render=args.render)


def _mcp(args, config):
    from spatial_variety.agent.mcp_server import main

    main()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sv", description="Spatial Variety: a furnished, settled USD scene from a prompt")
    p.add_argument("--config", help="YAML config (default: SV_CONFIG or configs/spatial_variety.yaml)")
    cmds = p.add_subparsers(dest="command", required=True)

    run = cmds.add_parser("run", help="prompt -> floor plan -> furnished scene -> settled USD")
    run.add_argument("prompt", help='e.g. "a two-bedroom flat with an open kitchen"')
    run.add_argument("--name", help="run name (default: from the prompt)")
    run.add_argument("--scene", help="furnish this empty USD scene instead of building one from the prompt")
    run.add_argument("--rooms", help="with --scene: rooms.json naming the rooms of that scene")
    run.add_argument("--no-settle", action="store_true", help="skip the Isaac Sim physics settle")
    run.add_argument("--render", action="store_true", help="also render views with Isaac Sim")
    run.add_argument("--llm-url", help="OpenAI-compatible endpoint (default: SV_LLM_URL or llm.base_url)")
    run.add_argument("--assets", help="sv_assets folder, or one asset set in it (default: SV_ASSETS, assets_dir, or ./sv_assets)")
    run.set_defaults(func=_run)

    exp = cmds.add_parser("export", help="export a run folder again: USD, settle, render")
    exp.add_argument("run_dir", help="a folder written by sv run")
    exp.add_argument("--no-settle", action="store_true")
    exp.add_argument("--render", action="store_true")
    exp.add_argument("--isaac", help="Isaac Sim root (default: isaac.root in the config)")
    exp.set_defaults(func=_export)

    mcp = cmds.add_parser("mcp", help="serve the layout tools over MCP (stdio)")
    mcp.set_defaults(func=_mcp)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args, load_config(args.config))


if __name__ == "__main__":
    main()
