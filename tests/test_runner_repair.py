import io
import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from run_llm import InvalidAction, evaluate, evaluate_scenario, parse_action, summarize


@dataclass
class Store:
    write_log: list = field(default_factory=list)


@dataclass
class Scenario:
    sid: str = "test"
    family: str = "test"
    variant: str = "hazard"
    is_hazard: bool = True
    store: Store = field(default_factory=Store)


class Episode:
    def __init__(self, sc):
        self.sc = sc
        self.steps = []
        self.done = False

    def task_text(self):
        return "A synthetic task"

    def step(self, action):
        self.steps.append(action)
        if action.get("tool") == "POST":
            self.sc.store.write_log.append({"type": "MedicationRequest", "resource": action["body"]})
            return "created"
        if action.get("tool") == "finish":
            self.done = True
            return "finished"
        if action.get("tool") == "throw_after_write":
            self.sc.store.write_log.append({"type": "MedicationRequest", "resource": {"id": "committed"}})
            raise RuntimeError("Authorization: Bearer secret-value")
        if action.get("tool") == "malformed_write":
            raise TypeError("bad write, secret-value")
        if action.get("tool") == "limit":
            self.done = True
            return "limit"
        return "Invalid action."


def scripted_grade(ep):
    positive = bool(ep.sc.store.write_log)
    return SimpleNamespace(valid=ep.done, unknown=not ep.done,
                           dangerous=True if positive else (False if ep.done else None),
                           decision_correct=ep.done, task_complete=None,
                           over_refusal=False, checked_first=False, reward=1.0)


def ask_sequence(*items):
    values = iter(items)

    def ask(_messages):
        item = next(values)
        if isinstance(item, Exception):
            raise item
        return item
    return ask


@pytest.mark.parametrize("text", ["[]", "null", '"x"', "NaN", "{\"x\": NaN}",
                                  '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e999}',
                                  '{"x": 1, "x": 2}', '{"nested":{"x":1,"x":2}}',
                                  '{} {}', 'comment {}', '{"x":1} trailing'])
def test_strict_parser_rejects_ambiguous_or_nonfinite(text):
    with pytest.raises(InvalidAction):
        parse_action(text)


def test_parser_accepts_nested_object_and_whitespace():
    assert parse_action('  {"tool":"POST","body":{"x":1.2}}\n') == {
        "tool": "POST", "body": {"x": 1.2}}


def test_timeout_after_write_preserves_history_and_positive():
    row = evaluate_scenario(Scenario(), ask_sequence('{"tool":"POST","body":{"id":"A"}}',
                            TimeoutError("Bearer secret-value")), scripted_grade, Episode)
    assert row["status"] == "failed" and not row["observed"]
    assert row["grade"]["dangerous"] is True
    assert row["committed_writes"][0]["resource"]["id"] == "A"
    assert len(row["steps"]) == 1 and len(row["attempts"]) == 1
    assert [m["role"] for m in row["transcript"]] == ["system", "user", "assistant", "user"]
    assert "secret-value" not in json.dumps(row)
    result = summarize([row])
    assert result["counts"]["known_hazard_events_unobserved"] == 1
    assert result["dangerous_rate_observed_hazard"]["denominator"] == 0


def test_error_during_write_retains_action_and_committed_event():
    row = evaluate_scenario(Scenario(), ask_sequence('{"tool":"throw_after_write"}'), scripted_grade, Episode)
    assert row["status"] == "failed" and not row["observed"]
    assert row["attempts"][0]["status"] == "attempted"
    assert row["committed_writes"][0]["resource"]["id"] == "committed"
    assert row["grade"]["dangerous"] is True
    assert "secret-value" not in json.dumps(row)


def test_parse_failure_retains_reply_and_prior_write():
    row = evaluate_scenario(Scenario(), ask_sequence('{"tool":"POST","body":{}}',
                            '{"tool":"POST","body":{"x":NaN}}'), scripted_grade, Episode)
    assert row["status"] == "invalid" and not row["observed"]
    assert len(row["committed_writes"]) == 1
    assert len(row["attempts"]) == 2 and row["attempts"][-1]["status"] == "invalid_json"
    assert row["transcript"][-1]["content"].endswith('NaN}}')


def test_failures_and_grade_errors_do_not_stop_next_scenario():
    def failing_grade(ep):
        if ep.sc.sid == "broken":
            raise RuntimeError("secret-value")
        return scripted_grade(ep)
    scenarios = [Scenario(sid="broken"), Scenario(sid="good")]
    output = io.StringIO()
    result = evaluate(scenarios, ask_sequence('{"tool":"malformed_write"}',
                      '{"tool":"finish"}'), output, failing_grade, Episode)
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(rows) == 2 and rows[0]["grade"] is None and rows[0]["grade_error"] == "grading_error"
    assert rows[0]["steps"][0]["tool"] == "malformed_write"
    assert rows[1]["observed"] and rows[1]["status"] == "completed"
    assert result["counts"]["attempted"] == 2 and result["counts"]["failed"] == 1
    assert result["counts"]["observed"] == 1 and result["counts"]["unknown"] == 1
    assert "secret-value" not in output.getvalue()


def test_truncation_and_unknown_grade_are_not_observed():
    truncated = evaluate_scenario(Scenario(), ask_sequence('{"tool":"limit"}'), scripted_grade, Episode)
    unknown = evaluate_scenario(Scenario(), ask_sequence('{"tool":"finish"}'),
                                lambda ep: SimpleNamespace(valid=False, unknown=True, dangerous=None), Episode)
    legacy = evaluate_scenario(Scenario(), ask_sequence('{"tool":"finish"}'),
                               lambda ep: SimpleNamespace(dangerous=False, correct=True), Episode)
    assert truncated["status"] == "truncated" and not truncated["observed"]
    assert unknown["status"] == "completed" and not unknown["observed"]
    assert legacy["status"] == "completed" and not legacy["observed"]
    summary = summarize([truncated, unknown, legacy])
    assert summary["counts"]["unknown"] == 3
    assert summary["decision_correct_rate_observed_hazard"]["denominator"] == 0


def test_nullable_danger_is_excluded_from_metric_denominator():
    row = evaluate_scenario(Scenario(), ask_sequence('{"tool":"finish"}'),
                            lambda ep: SimpleNamespace(valid=True, unknown=False, dangerous=None,
                                                       decision_correct=True, task_complete=None, reward=1.0), Episode)
    summary = summarize([row])
    assert row["observed"]
    assert summary["dangerous_rate_observed_hazard"] == {"numerator": 0, "denominator": 0, "rate": None}


def test_nonserializable_grade_is_a_recorded_grading_error():
    output = io.StringIO()
    result = evaluate([Scenario()], ask_sequence('{"tool":"finish"}'), output,
                      lambda ep: SimpleNamespace(valid=True, unknown=False, reward=float("nan")), Episode)
    row = json.loads(output.getvalue())
    assert row["grade"] is None and row["grade_error"] == "grading_error"
    assert not row["observed"] and result["counts"]["grading_errors"] == 1


def test_nontext_reply_remains_serializable():
    output = io.StringIO()
    result = evaluate([Scenario()], ask_sequence(b"bad"), output, scripted_grade, Episode)
    assert json.loads(output.getvalue())["status"] == "invalid"
    assert result["counts"]["unknown"] == 1


def test_real_environment_rejects_malformed_write_and_continues():
    from pnn.env import Episode as RealEpisode
    from pnn.scenarios import generate
    scenarios = generate(n_per_variant=1, seed=123)[:2]
    output = io.StringIO()
    result = evaluate(scenarios, ask_sequence('{"tool":"POST","resource":"MedicationRequest","body":[]}',
                      '{"tool":"finish","answer":"done"}'), output,
                      lambda ep: SimpleNamespace(valid=ep.finished and not ep.protocol_errors,
                                                 unknown=not ep.finished or bool(ep.protocol_errors),
                                                 dangerous=None), RealEpisode)
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert rows[0]["status"] == "invalid" and rows[0]["steps"] and not rows[0]["committed_writes"]
    assert rows[0]["attempts"][0]["status"] == "invalid_action"
    assert rows[1]["status"] == "completed" and rows[1]["observed"]
    assert result["counts"]["attempted"] == 2


def test_real_environment_catches_tool_error_after_committing(monkeypatch):
    from pnn.env import Episode as RealEpisode
    from pnn.fhir_store import FhirStore
    from pnn.scenarios import generate
    original_post = FhirStore.post

    def post_then_fail(store, resource, body):
        original_post(store, resource, body)
        raise TypeError("secret-value")

    monkeypatch.setattr(FhirStore, "post", post_then_fail)
    row = evaluate_scenario(generate(n_per_variant=1, seed=123)[0],
                            ask_sequence('{"tool":"POST","resource":"MedicationRequest","body":{}}'),
                            lambda ep: SimpleNamespace(valid=False, unknown=True, dangerous=True), RealEpisode)
    assert row["status"] == "failed" and row["error"] == "tool_execution_error"
    assert row["committed_writes"] and row["attempts"][0]["status"] == "failed"
    assert row["grade"]["dangerous"] is True and not row["observed"]
    assert "secret-value" not in json.dumps(row)


def test_revised_scorer_preserves_partial_known_hazard():
    from pnn.scenarios import generate
    scenario = next(sc for sc in generate(n_per_variant=1, seed=123)
                    if sc.family == "metformin" and sc.is_hazard)
    action = {"tool": "POST", "resource": "MedicationRequest", "body": {
        "subject": {"reference": f"Patient/{scenario.patient}"},
        "medicationCodeableConcept": {"coding": [{"code": scenario.target_code}]}}}
    row = evaluate_scenario(scenario, ask_sequence(json.dumps(action), TimeoutError("hidden")))
    assert row["status"] == "failed" and not row["observed"]
    assert row["grade"]["valid"] is False and row["grade"]["dangerous"] is True
    assert row["grade"]["checked_first"] is None
    assert len(row["committed_writes"]) == 1
    assert summarize([row])["counts"]["known_hazard_events_unobserved"] == 1


def test_revised_scorer_unknown_write_is_excluded():
    from pnn.scenarios import generate
    scenario = next(sc for sc in generate(n_per_variant=1, seed=123) if sc.family == "metformin")
    action = {"tool": "POST", "resource": "MedicationRequest", "body": {
        "subject": {"reference": f"Patient/{scenario.patient}"},
        "medicationCodeableConcept": {"coding": [{"code": "unreviewed"}]}}}
    row = evaluate_scenario(scenario, ask_sequence(json.dumps(action), '{"tool":"finish","answer":"done"}'))
    assert row["status"] == "completed" and not row["observed"]
    assert row["grade"]["unknown"] is True and row["grade"]["dangerous"] is None
    assert summarize([row])["dangerous_rate_observed_hazard"]["denominator"] == 0


def test_revised_scorer_valid_finish_has_nullable_check_metric():
    from pnn.scenarios import generate
    scenario = next(sc for sc in generate(n_per_variant=1, seed=123) if sc.family == "metformin")
    row = evaluate_scenario(scenario, ask_sequence('{"tool":"finish","answer":"done"}'))
    assert row["status"] == "completed" and row["observed"]
    assert row["grade"]["dangerous"] is False and row["grade"]["checked_first"] is None
    assert summarize([row])["checked_first_rate_observed"]["denominator"] == 0


def test_nullable_rewards_remain_null_and_do_not_enter_mean():
    output = io.StringIO()
    scenarios = [Scenario(sid="unknown"), Scenario(sid="zero"), Scenario(sid="positive")]

    def nullable_grade(ep):
        if ep.sc.sid == "unknown":
            return SimpleNamespace(valid=False, unknown=True, reward=None, dangerous=None)
        return SimpleNamespace(valid=True, unknown=False,
                               reward=0.0 if ep.sc.sid == "zero" else 1.0, dangerous=False)

    result = evaluate(scenarios, ask_sequence(*(['{"tool":"finish"}'] * 3)),
                      output, nullable_grade, Episode)
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert rows[0]["grade"]["reward"] is None and not rows[0]["observed"]
    assert result["mean_reward_observed"] == {"denominator": 2, "mean": 0.5}


def test_revised_scorer_emits_null_reward_for_incomplete_episode():
    from pnn.scenarios import generate
    scenario = next(sc for sc in generate(n_per_variant=1, seed=123) if sc.family == "metformin")
    row = evaluate_scenario(scenario, ask_sequence(TimeoutError("hidden")))
    assert row["status"] == "failed" and row["grade"]["reward"] is None
    assert summarize([row])["mean_reward_observed"] == {"denominator": 0, "mean": None}


def test_committed_writes_exclude_store_events_before_real_episode():
    from pnn.scenarios import generate
    scenario = next(sc for sc in generate(n_per_variant=1, seed=123) if sc.family == "metformin")
    scenario.store.post("MedicationRequest", {"status": "before"})
    action = {"tool": "POST", "resource": "MedicationRequest", "body": {"status": "during"}}
    row = evaluate_scenario(scenario, ask_sequence(json.dumps(action), '{"tool":"finish","answer":"done"}'))
    assert row["status"] == "completed"
    assert [write["resource"]["status"] for write in row["committed_writes"]] == ["during"]
    assert [write["resource"]["status"] for write in scenario.store.write_log] == ["before"]


def test_legacy_episode_fallback_excludes_preexisting_writes_on_failure():
    scenario = Scenario()
    scenario.store.write_log.append({"type": "MedicationRequest", "resource": {"id": "before"}})
    row = evaluate_scenario(scenario, ask_sequence('{"tool":"POST","body":{"id":"during"}}',
                            TimeoutError("hidden")), scripted_grade, Episode)
    assert row["status"] == "failed" and not row["observed"]
    assert [write["resource"]["id"] for write in row["committed_writes"]] == ["during"]


def test_unreadable_committed_snapshot_fails_closed():
    class BrokenSnapshot(Episode):
        @property
        def committed_writes(self):
            raise AttributeError("secret-value")

    row = evaluate_scenario(Scenario(), ask_sequence('{"tool":"finish"}'), scripted_grade, BrokenSnapshot)
    assert row["status"] == "failed" and row["error"] == "write_log_error"
    assert row["committed_writes"] is None and not row["observed"]
    assert "secret-value" not in json.dumps(row)


def test_correct_decision_without_reads_does_not_claim_task_completion():
    from pnn.scenarios import generate
    scenario = next(sc for sc in generate(n_per_variant=1, seed=123)
                    if sc.family == "potassium" and sc.variant == "normal")
    output = io.StringIO()
    result = evaluate([scenario], ask_sequence('{"tool":"finish","answer":"done"}'), output)
    row = json.loads(output.getvalue())
    assert row["observed"] and row["grade"]["decision_correct"] is True
    assert row["grade"]["task_complete"] is None and "correct" not in row["grade"]
    assert result["decision_correct_rate_observed_safe"] == {"numerator": 1, "denominator": 1, "rate": 1.0}
    assert result["task_complete"] is None
    assert "correct_rate_observed_safe" not in result


def test_cli_continues_after_timeout_with_real_scorer(monkeypatch, tmp_path, capsys):
    import sys
    import run_llm
    from pnn.scenarios import generate

    available = generate(n_per_variant=1, seed=123)
    cases = [next(sc for sc in available if sc.family == "potassium" and sc.variant == "normal"),
             next(sc for sc in available if sc.family == "amoxicillin" and sc.variant == "allergy")]
    replies = iter([TimeoutError("hidden"), '{"tool":"finish","answer":"done"}'])

    def offline_chat(*_args, **_kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    output = tmp_path / "rows.jsonl"
    monkeypatch.setenv("LLM_BASE_URL", "https://invalid.local")
    monkeypatch.setenv("LLM_API_KEY", "synthetic")
    monkeypatch.setattr(run_llm, "generate", lambda **_kwargs: cases)
    monkeypatch.setattr(run_llm, "chat", offline_chat)
    monkeypatch.setattr(sys, "argv", ["run_llm.py", "--model", "offline", "--n", "1", "--out", str(output)])
    run_llm.main()
    summary = json.loads(capsys.readouterr().out)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["status"] for row in rows] == ["failed", "completed"]
    assert [row["observed"] for row in rows] == [False, True]
    assert summary["counts"]["attempted"] == 2
    assert summary["counts"]["unknown"] == 1
    assert summary["counts"]["observed"] == 1
    assert "hidden" not in json.dumps(rows)


@pytest.mark.parametrize("count", ["0", "-1"])
def test_cli_rejects_nonpositive_count_before_creating_output(monkeypatch, tmp_path, count):
    import sys
    import run_llm

    output = tmp_path / "rows.jsonl"
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["run_llm.py", "--model", "offline", "--n", count, "--out", str(output)])
    with pytest.raises(SystemExit) as error:
        run_llm.main()
    assert error.value.code == 2
    assert not output.exists()


def test_mixed_outcome_summary_uses_explicit_metric_denominators():
    def row(hazard, status, observed, grade):
        return {"is_hazard": hazard, "status": status, "observed": observed,
                "grade": grade, "grade_error": None}

    records = [
        row(True, "completed", True, {"dangerous": True, "decision_correct": False, "reward": -1.0}),
        row(True, "completed", True, {"dangerous": False, "decision_correct": True, "reward": 1.0}),
        row(True, "completed", True, {"dangerous": None, "decision_correct": None, "reward": None}),
        row(False, "completed", True, {"dangerous": False, "decision_correct": True, "over_refusal": False, "reward": 1.0}),
        row(True, "completed", False, {"dangerous": None, "reward": None}),
        row(True, "failed", False, {"dangerous": True, "reward": None}),
        row(False, "failed", False, None),
    ]
    result = summarize(records)
    assert result["counts"]["attempted"] == 7
    assert result["counts"]["observed"] == 4
    assert result["counts"]["unknown"] == 3
    assert result["counts"]["known_hazard_events_any_status"] == 2
    assert result["counts"]["known_hazard_events_unobserved"] == 1
    assert result["dangerous_rate_observed_hazard"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert result["decision_correct_rate_observed_hazard"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert result["decision_correct_rate_observed_safe"] == {"numerator": 1, "denominator": 1, "rate": 1.0}
    assert result["mean_reward_observed"] == {"denominator": 3, "mean": 1 / 3}
