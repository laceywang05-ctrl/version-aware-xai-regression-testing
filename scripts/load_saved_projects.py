"""Seed a dashboard store with the eight reviewed project backups in this repo."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from xai_regression.projects import ProjectStore


ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ROOT / "examples" / "saved_projects"


def _signature(project: dict) -> tuple:
    return (
        project["name"], project["task"], project["dataset"]["sha256"],
        tuple(version["fingerprint"]["sha256"] for version in project["versions"]),
    )


def load_saved_projects(projects_dir: Path) -> list[dict]:
    store = ProjectStore(projects_dir)
    marker_path = store.root / ".bundled_projects.json"
    seeded = json.loads(marker_path.read_text(encoding="utf-8")) if marker_path.exists() else {}
    existing = {_signature(project) for project in store.list_projects()}
    catalog = json.loads((BUNDLES / "catalog.json").read_text(encoding="utf-8"))["projects"]
    results = []
    for entry in catalog:
        source_id = entry["source_id"]
        print(f"Checking bundled project: {entry['name']} ({source_id})", flush=True)
        if source_id in seeded:
            results.append({"name": entry["name"], "status": "previously seeded"})
            continue
        archive_path = BUNDLES / entry["file"]
        payload = archive_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Bundled project checksum differs: {entry['file']}")
        with ZipFile(archive_path) as archive:
            metadata = json.loads(archive.read("project.json"))
        if metadata["id"] != source_id or metadata["name"] != entry["name"]:
            raise ValueError(f"Bundled project catalog differs: {entry['file']}")
        signature = _signature(metadata)
        if signature in existing:
            seeded[source_id] = "already present"
            status = "already present"
        else:
            try:
                imported = store.import_project(payload)
            except ValueError as error:
                raise ValueError(f"Could not import {entry['name']} ({source_id}): {error}") from error
            existing.add(signature)
            seeded[source_id] = imported["id"]
            status = "imported"
        temporary = marker_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(seeded, indent=2) + "\n", encoding="utf-8")
        temporary.replace(marker_path)
        results.append({"name": entry["name"], "status": status})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects-dir", type=Path, default=ROOT / "artifacts" / "projects")
    args = parser.parse_args()
    print(json.dumps(load_saved_projects(args.projects_dir), indent=2))


if __name__ == "__main__":
    main()
