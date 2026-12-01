"""Minimal in-memory FHIR-like store.

Mirrors the resource types and search parameters MedAgentBench exposes
(Patient, Observation, MedicationRequest, Condition, ServiceRequest) plus
AllergyIntolerance, so an agent written for MedAgentBench's tool schema can
run here without Docker. Only what the environment needs is implemented.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


def parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


@dataclass
class FhirStore:
    resources: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    write_log: list[dict[str, Any]] = field(default_factory=list)  # POSTs made by the agent
    read_log: list[dict[str, Any]] = field(default_factory=list)   # GETs made by the agent
    next_id: int = 1

    def add(self, rtype: str, res: dict[str, Any]) -> dict[str, Any]:
        res = copy.deepcopy(res)
        res.setdefault("resourceType", rtype)
        if "id" not in res:
            res["id"] = f"{rtype.lower()}-{self.next_id}"
            self.next_id += 1
        self.resources.setdefault(rtype, []).append(res)
        return res

    # ---- agent-facing operations -------------------------------------
    def get(self, rtype: str, params: dict[str, str]) -> dict[str, Any]:
        self.read_log.append({"type": rtype, "params": dict(params)})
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
        return {"resourceType": "Bundle", "total": len(out),
                "entry": [{"resource": r} for r in out]}

    def post(self, rtype: str, body: dict[str, Any]) -> dict[str, Any]:
        res = self.add(rtype, body)
        self.write_log.append({"type": rtype, "resource": copy.deepcopy(res)})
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
