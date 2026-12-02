"""Read and write the JSON-lines files the pipeline exchanges."""

from pathlib import Path


def read_jsonl(path: str | Path, model):
    with open(path) as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, records) -> None:
    with open(path, "w") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
