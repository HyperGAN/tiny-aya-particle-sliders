"""Package native JSON and raw decision receipts for independent offline inspection."""

import argparse
import fcntl
import io
import sqlite3
import tarfile
from hashlib import sha256
from pathlib import Path

from native import SOURCE, file_hash
from particle_sliders_vibe import canonical


def pack(root, destination, frozen=False):
    selected = set()
    for pat in (
        "tariff/*.json",
        "frozen/frozen-source.json",
        "dev-controls.json",
        "dev-off-scores.json",
        "base-replies/*.json",
        "seed-*/**/*.json",
    ):
        selected.update(root.glob(pat))
    # Historical teaching rows have their original native hash and are only needed once.
    selected = {p for p in selected if p.name != "teachers.json"}
    if frozen:
        selected.update(
            [root / "frozen/teachers.json", root / "frozen/frozen-targets.pt"]
        )
    members = {str(p.relative_to(root)): p for p in selected}
    if frozen:
        history = [
            SOURCE / "fit-checks.json",
            SOURCE / "result.json",
            *sorted((SOURCE / "readings").glob("*.json")),
        ]
        members.update({f"history/{p.relative_to(SOURCE)}": p for p in history})
    with (root / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        with sqlite3.connect(f"file:{root}/billing.sqlite?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            ledger = [dict(r) for r in db.execute("select * from attempts order by id")]
        for row in ledger:
            if not row["receipt"]:
                raise RuntimeError("A dispatch has not been reconciled")
            members[row["receipt"]] = root / row["receipt"]
        blobs = {name: path.read_bytes() for name, path in sorted(members.items())}
    # Public records contain request content and model receipts, never request headers.
    with tarfile.open(destination, "w:xz") as tar:

        def add_bytes(name, blob):
            info = tarfile.TarInfo(name)
            info.mtime = 0
            info.mode = 0o644
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))

        for name, blob in blobs.items():
            add_bytes(name, blob)
        add_bytes("billing-rows.json", (canonical(ledger) + "\n").encode())
        add_bytes(
            "files.json",
            (
                canonical(
                    {name: sha256(blob).hexdigest() for name, blob in blobs.items()}
                )
                + "\n"
            ).encode(),
        )
    with tarfile.open(destination, "r:xz") as check:
        assert len(check.getmembers()) == len(members) + 2
    return {
        "files": len(members) + 2,
        "attempts": len(ledger),
        "sha256": file_hash(destination),
        "bytes": destination.stat().st_size,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--frozen",
        action="store_true",
        help="Include the shared teaching JSON and native target tensors once",
    )
    args = p.parse_args()
    print(pack(args.root, args.destination, args.frozen))
