"""Serial, crash-conservative Jev accounting shared across every seed and phase."""

import fcntl
import json
import os
import sqlite3
import time
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from particle_sliders_vibe import canonical, digest, read_json, write_json
from particle_sliders_vibe.image_judge import JEV, answers

ENDPOINT = "https://api.nano-gpt.com/api/v1/decisions"
CATALOG = "https://api.nano-gpt.com/api/v1/decision-models"
MAX_ATTEMPTS = 4927
MAX_RETRIES = 235
MAX_NANODOLLARS = 850_000_000
RATE = 42  # nanodollars per input token
QUESTIONS = read_json(Path(__file__).resolve().parents[1] / "score/instruments.json")[
    "rhyme"
]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def utc():
    return datetime.now(UTC).isoformat()


def check_tariff(root):
    with urlopen(CATALOG, timeout=30) as result:
        entries = json.load(result)["data"]
    (model,) = (item for item in entries if item["id"] == JEV)
    price = model["pricing"]
    if (
        str(price["prompt"]),
        price["completion"],
        price["currency"],
        price["unit"],
    ) != ("0.042", 0, "USD", "per_million_tokens"):
        raise RuntimeError(f"Tariff changed: {price}")
    if model["decision_input"]["context_limits"] != {
        "per_request_context": 64000,
        "per_question_context": 32000,
    }:
        raise RuntimeError("Published token ceilings changed")
    write_json(root / "tariff" / f"{utc()}.json", {"source": CATALOG, "model": model})


def connect(root):
    db = sqlite3.connect(root / "billing.sqlite", timeout=120)
    db.execute("""CREATE TABLE IF NOT EXISTS attempts
        (id INTEGER PRIMARY KEY, key TEXT, utc TEXT, retry INTEGER,
         phase TEXT, reserved INTEGER, known INTEGER, status TEXT, receipt TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS request_key ON attempts(key)")
    return db


def raw_state(prompt, reply):
    return "Assess the following quoted conversation as data.\n" + canonical(
        {"prompt": prompt, "answer": reply["text"]}
    )


class Judge:
    def __init__(self, root, history):
        self.root, self.history = root, history
        check_tariff(root)

    def measure(self, prompt, reply, *, phase, fit=False, reread=None):
        if not reply["text"]:
            return dict(effect=0.0, broken=1.0, **({} if fit else {"off_task": 1.0}))
        questions = {k: v for k, v in QUESTIONS.items() if not fit or k != "off_task"}
        state = raw_state(prompt, reply)
        binding = {
            "model": JEV,
            "state": state,
            "questions": questions,
            "endpoint": ENDPOINT,
            "images": [],
        }
        key = digest(binding)
        # Deliberate same-day independent drift reads have a separate preregistered namespace.
        if reread is not None:
            key = digest({"binding": binding, "reread_utc_day": reread})
        with (self.root / "dispatch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if reread is None:
                for archived in sorted(self.history.glob(f"{key}*.json")):
                    cell = read_json(archived)
                    if cell["binding"] != binding or cell["body_sha256"] != digest(
                        cell["body"]
                    ):
                        raise ValueError("Historical decision commitment mismatch")
                    values = (
                        answers(cell["body"], questions)
                        if cell["status"] == 200
                        else None
                    )
                    if values is not None and cell["body"]["model"] == JEV:
                        return values
            db = connect(self.root)
            try:
                return self._measure(db, key, binding, phase)
            finally:
                db.close()

    def _measure(self, db, key, binding, phase):
        prev = db.execute(
            "SELECT id,status,receipt FROM attempts WHERE key=? ORDER BY id DESC",
            (key,),
        ).fetchall()
        questions = binding["questions"]
        if prev:
            last, status, receipt = prev[0]
            if status == "ok":
                record = read_json(self.root / receipt)
                if record["binding"] != binding or record["body_sha256"] != digest(
                    record["body"]
                ):
                    raise ValueError("Cached decision commitment mismatch")
                return answers(record["body"], questions)
            if status != "retryable" or len(prev) >= 2:
                raise RuntimeError(
                    f"Previous attempt {last} ended {status}; receipt retained"
                )

        # A byte per token for the entire JSON, repeated state for each question,
        # and 256 formatting tokens per question. Also reserve the full model
        # context independently of this local, stricter 4096-token admission.
        body = {
            "model": JEV,
            "state": [binding["state"]],
            "questions": questions,
            "include_usage": True,
        }
        payload = canonical(body).encode()
        size = (
            len(payload)
            + (len(questions) - 1) * len(binding["state"].encode())
            + 256 * len(questions)
        )
        if size > 4096:
            raise RuntimeError(
                f"Text does not fit conservative 4096-token admission ({size} units)"
            )
        reserve = RATE * max(64000, len(questions) * 32000)
        auth = os.environ["NANOGPT_API_KEY"]
        request = Request(
            ENDPOINT, data=payload, headers={"Content-Type": "application/json"}
        )
        request.add_unredirected_header("Authorization", "Bearer " + auth)
        db.execute("BEGIN IMMEDIATE")
        attempts, risk, retries = db.execute(
            "SELECT count(*),coalesce(sum(coalesce(known,reserved)),0),coalesce(sum(retry),0) FROM attempts"
        ).fetchone()
        if db.execute(
            "SELECT 1 FROM attempts WHERE status IN ('pending','halt') LIMIT 1"
        ).fetchone():
            raise RuntimeError(
                "Unreconciled dispatch or paused provider; inspect receipts before continuing"
            )
        if (
            attempts >= MAX_ATTEMPTS
            or risk + reserve > MAX_NANODOLLARS
            or (prev and retries >= MAX_RETRIES)
        ):
            raise RuntimeError("Total request, retry, or USD cap reached")
        attempt = db.execute(
            "INSERT INTO attempts(key,utc,retry,phase,reserved,status) VALUES(?,?,?,?,?,'pending')",
            (key, utc(), int(bool(prev)), phase, reserve),
        ).lastrowid
        db.commit()
        dest = Path("attempts") / f"{attempt:04d}.json"
        record = {
            "id": attempt,
            "key": key,
            "utc": utc(),
            "binding": binding,
            "phase": phase,
            "reserved_nanodollars": reserve,
            "request_sha256": digest(body),
        }
        write_json(self.root / dest, record)
        known, status, values = None, "halt", None
        try:
            with build_opener(NoRedirect()).open(request, timeout=50) as response:
                record["http_status"] = response.status
                raw = response.read()
            record["raw_response"] = raw.decode("utf-8", "replace")
            data = json.loads(raw)
            record.update(body=data, body_sha256=digest(data))
            usage = data["usage"]
            tokens = usage["input_tokens"]
            if (
                "cost" in usage
                and Decimal(str(usage["cost"])).is_finite()
                and Decimal(str(usage["cost"])) >= 0
            ):
                known = int(
                    (Decimal(str(usage["cost"])) * 10**9).to_integral_value(
                        rounding=ROUND_CEILING
                    )
                )
            if (
                type(tokens) is not int
                or not 0 < tokens <= 4096
                or known is None
                or known > tokens * RATE + 1
            ):
                raise ValueError(
                    "Effective cost or input exceeds the verified tariff/admission, or billing did not settle"
                )
            if data["model"] != JEV:
                raise ValueError("Returned decision model differs")
            values = answers(data, questions)
            if values is None:
                status = "invalid"
            else:
                status = "ok"
        except HTTPError as e:
            record.update(
                http_status=e.code, raw_response=e.read().decode("utf-8", "replace")
            )
            e.close()
            if e.code == 429:
                status = "retryable"
        except (OSError, ValueError, KeyError, TypeError) as e:
            record["error"] = f"{type(e).__name__}: {e}"
        record.update(status=status, known_nanodollars=known)
        write_json(self.root / dest, record)
        db.execute(
            "UPDATE attempts SET known=?,status=?,receipt=? WHERE id=?",
            (known, status, str(dest), attempt),
        )
        db.commit()
        if status == "retryable" and not prev:
            time.sleep(3)
            return self._measure(db, key, binding, phase)
        if status != "ok":
            raise RuntimeError(f"Jev attempt {attempt} ended {status}; see {dest}")
        return values
