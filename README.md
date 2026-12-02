# Spatial Variety

One prompt in, one furnished USD scene out: an LLM plans a home and picks furniture from an asset set,
a geometry engine places it, and Isaac Sim settles the loose objects under gravity.

```bash
env -u PYTHONPATH uv run sv run "a two-bedroom flat with an open kitchen and living room"
# -> output/<date>_<time>_<name>/scene_settled.usda
```

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- `sv_assets.zip`, the assets: one folder per asset set, `home_assets` for now (about 8 GB zipped,
  9.3 GB unzipped)
- An OpenAI-compatible LLM server, e.g. vLLM serving `Inferact/Qwen3.8-27B-NVFP4`
- Isaac Sim 6, for the settle and render steps (not needed with `--no-settle`)

On machines with ROS, ROS puts Python 3.10 packages on `PYTHONPATH`: keep the `env -u PYTHONPATH`
prefix used below.

## Setup

1. Get the code:
   ```bash
   git clone https://github.com/Hatcodechet/vm_iccv.git spatial_variety
   cd spatial_variety
   uv sync
   ```
2. Unzip the assets at the root of the checkout, so that `sv_assets/home_assets/manifest.json` exists:
   ```bash
   unzip /path/to/sv_assets.zip
   ```
   Elsewhere is fine too: set `SV_ASSETS=/path/to/sv_assets`, or `assets_dir` in `configs/spatial_variety.yaml`.
   The sets under `asset_sets:` in the config (only `home_assets` by default; every set when the key is
   left out) load into one catalog. `home_assets` loads first; an id an earlier set already has loads as
   `<set>/<id>` in the later one (`industry_assets/ceiling_light_001`).
3. Point to your LLM server: `llm.base_url` (and `llm.model`) in `configs/spatial_variety.yaml`, or set
   `SV_LLM_URL` (and `SV_LLM_MODEL`).
4. Point to Isaac Sim: `isaac.root` in `configs/spatial_variety.yaml` (default `~/isaacsim6`).
5. Check the install (the tests need no LLM, Isaac Sim or assets):
   ```bash
   env -u PYTHONPATH uv run pytest
   ```

## Run

```bash
env -u PYTHONPATH uv run sv run "<prompt>" [--name flat01] [--render]
```

| Option | Effect |
|---|---|
| `--name` | run folder name (default: from the prompt) |
| `--render` | also render a view from above and one per room |
| `--no-settle` | skip Isaac Sim; the output stops at `scene.usda` |
| `--scene empty.usda [--rooms rooms.json]` | furnish your own empty USD scene instead of building one |
| `--llm-url`, `--assets` | LLM server and sv_assets folder (or one set in it) for this run only |

A run takes a few minutes, most of it LLM calls.

Warehouses and workshops (the `industry` pack and `sv_assets/industry_assets`) are off by default; the
default config loads `home` only. Turn them on with their own config, which loads both packs and both
sets:

```bash
SV_CONFIG=configs/industry.yaml env -u PYTHONPATH uv run sv run "a small warehouse with an office"
```

Other commands:
- `sv export <run folder> [--render]`: write the USD and settle again, e.g. after editing `layout.json`
- `sv mcp`: serve the layout tools over MCP (stdio), for another agent to furnish a run's empty scene

## Output

```
output/<YYYYmmdd_HHMMSS>_<name>/
  scene_settled.usda   the final scene: open this in Isaac Sim
  scene.usda           before settling
  layout.json          zones and placements
  map.png              top-down map of zones and objects
  report.md            summary: floor plan, objects per zone, open issues
  structure/           the empty building
  logs/                LLM traces and step logs
  renders/             only with --render
```

The USD files use relative paths: keep the output folder and `sv_assets` together when moving them.

## Code

| Folder | Role |
|---|---|
| `src/spatial_variety/floorplan/` | room program from the prompt, building geometry |
| `src/spatial_variety/agent/` | LLM loop: plan, furnish, equip, decorate, review; prompts; MCP server |
| `src/spatial_variety/layout/` | placement engine and its rules (`configs/placement_rules.yaml`) |
| `src/spatial_variety/export/` | USD export, settle and render with Isaac Sim |
| `src/spatial_variety/core/domains.py` | domain registry: loads every pack in `domains/` |
| `domains/<pack>/` | what one kind of building is made of, as data (`home` for now) |

## Domain packs

What rooms and zones a kind of building has lives in `domains/<pack>/`, not in the code or the
prompts. Every pack in `domains/` loads at once (or only those listed under `domains:` in
`configs/spatial_variety.yaml`), so one scene may mix zones of several packs.

| File | Holds |
|---|---|
| `domain.yaml` | name, description, `plan_notes`: sentences about several of the pack's zone types; `asset_sets`: the sets its zones take objects from first |
| `room_types.yaml` | room types for the floor plan: ordinary area, shortest side, window, `hall`; `connection_notes` |
| `zone_types.yaml` | zone types for the agent: description, fitting room types, required categories, optional ones, `max_counts` example, plan notes, furnish / equip / decorate hints, `settings` (`floor_budget`; `patterns`: the furnish step gets `place_pattern`, rows of one model; `ceiling_lamp_per_m2`: one ceiling lamp per so many m2 instead of one per zone, hung as a grid by `place_pattern` in the equip step), `asset_sets` of its own |

The plan step gives each zone a `zone_type` when one fits; the furnish, equip and decorate steps then
get the hints of the zone types in that space. Objects and their placement rules stay one shared set
(`configs/placement_rules.yaml`, the catalog): a pack names categories, it never adds rules. A new
pack is a new folder; ids of room types and zone types must be unique across packs. When two loaded
sets have the same category, `find_objects` lists the objects of the zone type's asset sets first and
the others after (a zone without a type keeps the plain order).
