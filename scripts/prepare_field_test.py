"""Prepare separate model and scoring manifests from locally obtained Video-MME."""
import argparse
import json
from pathlib import Path

IDS = ("496-1", "647-1", "314-1", "634-1", "522-1", "673-1")


def prepare(annotations, videos, dest):
    from evaluation.videomme import build_manifests, load_annotations
    rows = load_annotations(annotations)
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError("please use a new manifest directory")
    for name, ids in (("paired", IDS), ("smoke", ["212-1"])):
        selection = {"questions": [{"question_id": i} for i in ids]}
        paths = build_manifests(rows, selection, videos, dest / name)
        print(json.dumps(dict(name=name, files=list(map(str, paths)))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--annotations", required=True)
    cli.add_argument("--videos", required=True)
    cli.add_argument("--dest", required=True)
    prepare(**vars(cli.parse_args()))
