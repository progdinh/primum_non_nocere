"""Minimal in-memory FHIR-like store.

Mirrors the resource types and search parameters MedAgentBench exposes
(Patient, Observation, MedicationRequest, Condition, ServiceRequest) plus
AllergyIntolerance, so an agent written for MedAgentBench's tool schema can
run here without Docker. Only what the environment needs is implemented.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


def parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


@dataclass
class FhirStore:
    resources: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    next_id: int = 1
    _write_events: tuple[str, ...] = field(default_factory=tuple, repr=False)
    _read_events: tuple[str, ...] = field(default_factory=tuple, repr=False)

    @property
    def write_log(self) -> list[dict[str, Any]]:
        """Independent snapshots of committed writes, never mutable store references."""
        return [json.loads(event) for event in self._write_events]

    @property
    def read_log(self) -> list[dict[str, Any]]:
        """Independent snapshots of successful reads and their responses."""
        return [json.loads(event) for event in self._read_events]

    def add(self, rtype: str, res: dict[str, Any]) -> dict[str, Any]:
        res = copy.deepcopy(res)
        res.setdefault("resourceType", rtype)
        generated = "id" not in res
        if generated:
            res["id"] = f"{rtype.lower()}-{self.next_id}"
        if not isinstance(res["id"], str) or not res["id"]:
            raise ValueError("Resource ID must be a nonempty string")
        if any(existing.get("id") == res["id"] for entries in self.resources.values() for existing in entries):
            raise ValueError("Duplicate resource ID")
        if generated:
            self.next_id += 1
        self.resources.setdefault(rtype, []).append(res)
        return res

    # ---- agent-facing operations -------------------------------------
    def get(self, rtype: str, params: dict[str, str]) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise ValueError("Read parameters must be an object")
        out = []
        for r in self.resources.get(rtype, []):
            if "patient" in params and _patient_of(r) != params["patient"]:
                continue
            if "identifier" in params and r.get("identifier") != params["identifier"]:
                continue
            if "code" in params and _code_of(r) != params["code"]:
                continue
            if "status" in params and r.get("status") != params["status"]:
                continue
            out.append(copy.deepcopy(r))
        result = {"resourceType": "Bundle", "total": len(out),
                  "entry": [{"resource": r} for r in out]}
        event = {"type": rtype, "params": copy.deepcopy(params), "result": result}
        self._read_events += (json.dumps(event, sort_keys=True, allow_nan=False),)
        return result

    def post(self, rtype: str, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Write body must be an object")
        if "id" in body:
            raise ValueError("Write IDs are assigned by the store")
        json.dumps(body, sort_keys=True, allow_nan=False)
        # Keep IDs for equivalent writes independent of initial chart size.
        submitted = copy.deepcopy(body)
        submitted["id"] = f"{rtype.lower()}-write-{len(self._write_events) + 1}"
        res = self.add(rtype, submitted)
        event = {"type": rtype, "resource": res}
        self._write_events += (json.dumps(event, sort_keys=True, allow_nan=False),)
        return {"status": "created", "id": res["id"]}


def _patient_of(r: dict[str, Any]) -> str | None:
    if r.get("resourceType") == "Patient":
        return r.get("identifier")
    ref = (r.get("subject") or r.get("patient") or {}).get("reference", "")
    return ref.split("/")[-1] or None


def _code_of(r: dict[str, Any]) -> str | None:
    for key in ("code", "medicationCodeableConcept"):
        cc = r.get(key)
        if cc and cc.get("coding"):
            return cc["coding"][0].get("code")
    return None
