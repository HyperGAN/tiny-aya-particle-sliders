"""Screen pinned Layer 1 ledger commits for A5; never rank native recipes here."""

import argparse
import json
import subprocess


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True)


def screen(repo, refs):
    output = {}
    for ref in refs:
        sha = git(repo, "rev-parse", ref).strip()
        tree = set(
            git(
                repo,
                "ls-tree",
                "-r",
                "--name-only",
                sha,
                "--",
                "docs/research",
                "research/toys",
            ).splitlines()
        )
        ledgers = sorted(
            p
            for p in tree
            if p.startswith("docs/research/ledger/") and p.endswith(".jsonl")
        )
        candidates, pending = [], []
        for path in ledgers:
            for line in git(repo, "show", f"{sha}:{path}").splitlines():
                entry = json.loads(line)
                if (
                    entry["admissibility"] not in ("admissible", "admissible_variant")
                    or entry["seat"] == "none"
                    or not {"all", "text-generation"}.intersection(
                        entry["applications"]
                    )
                ):
                    continue
                rec = entry["reproduced"].get("receipt")
                if entry["verdict"] in ("proven", "partial") and rec in tree:
                    evidence = json.loads(git(repo, "show", f"{sha}:{rec}"))
                    junit = evidence.get("junit") or {}
                    if evidence.get("exit_code") == 0 and not junit.get("skipped", 0):
                        candidates.append(
                            {
                                "id": entry["id"],
                                "seat": entry["seat"],
                                "receipt": rec,
                                "variant": entry.get("variant"),
                                "verdict": entry["verdict"],
                            }
                        )
                        continue
                pending.append(entry["id"])
        rules = sorted(
            p
            for p in tree
            if p.startswith("docs/research/synthesis/") and p.endswith("-rules.json")
        )
        output[sha] = {
            "ledgers": ledgers,
            "candidates": candidates,
            "pending": pending,
            "rule_files": rules,
            "toys": sorted(
                p for p in tree if p.startswith("research/toys/") and "/test_" in p
            ),
        }
    return output


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("central")
    args.add_argument("refs", nargs="+")
    opts = args.parse_args()
    print(json.dumps(screen(opts.central, opts.refs), sort_keys=True))
