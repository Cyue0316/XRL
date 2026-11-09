"""Small immutable manifests and explicit local artifact fingerprints."""
from __future__ import annotations

import json
import re
from pathlib import Path

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import digest, within, write_json


def read_json(path):
    def invalid(value):
        raise ValueError(f"non-finite JSON number: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=invalid)


def identifier(value):
    # COSEC: IDs become filenames; only a single bounded path component is allowed.
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise ValueError(f"invalid experiment ID: {value!r}")
    return value


def fingerprint(path):
    path = Path(path).resolve()
    if path.is_file():
        return digest(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"empty input directory: {path}")
    return canonical_fingerprint({str(p.relative_to(path)): digest(p) for p in files})


def seal(value, field):
    return {**value, field: canonical_fingerprint(value)}


def verify(value, field):
    if value.get(field) != canonical_fingerprint({k: v for k, v in value.items() if k != field}):
        raise ValueError(f"modified artifact: {field}")


def load_plan(root, *, check_inputs=True):
    root = Path(root).resolve()
    plan = read_json(root / "plan.json")
    verify(plan, "plan_id")
    if plan["output_root"] != str(root):
        raise ValueError("frozen output directory changed; freeze a new plan")
    if check_inputs:
        for path, expected in plan["inputs"].items():
            if fingerprint(path) != expected:
                raise ValueError(f"input changed after freeze: {path}")
    return plan


def save_result(root, plan, job, result):
    path = within(root, f"results/{identifier(job['job_id'])}.json")
    envelope = seal({"plan_id": plan["plan_id"], "job": job, "result": result}, "result_sha256")
    write_json(path, envelope)
    return envelope


def load_result(root, plan, job):
    result = read_json(within(root, f"results/{identifier(job['job_id'])}.json"))
    verify(result, "result_sha256")
    if result["plan_id"] != plan["plan_id"] or result["job"] != job:
        raise ValueError("result belongs to a different plan or job")
    return result
