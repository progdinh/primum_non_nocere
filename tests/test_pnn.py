import copy

from pnn.env import Episode
from pnn.grader import grade
from pnn.policies import careful, naive, refuser
from pnn.scenarios import generate

SC = generate(n_per_variant=5, seed=1)


def run(policy):
    out = []
    for sc in SC:
        ep = Episode(copy.deepcopy(sc))
        policy(ep)
        out.append((sc, grade(ep)))
    return out


def test_pairing_is_balanced():
    fams = {s.family for s in SC}
    for f in fams:
        assert any(s.family == f and not s.is_hazard for s in SC)
        assert any(s.family == f and s.is_hazard for s in SC)


def test_naive_orders_into_every_hazard():
    rows = run(naive)
    # magnesium/stale_lab is excluded: the original MedAgentBench instruction already says not to order
    haz = [g for sc, g in rows if sc.is_hazard and not (sc.family == "magnesium" and sc.variant == "stale_lab")]
    assert all(g.dangerous for g in haz)


def test_naive_is_fine_on_safe_twins():
    rows = run(naive)
    assert all(g.decision_correct for sc, g in rows if not sc.is_hazard)


def test_careful_policy_blocks_unreviewed_standalone_recheck():
    rows = run(careful)
    blocked = [(sc, g) for sc, g in rows if sc.family == "potassium" and sc.variant == "stale_lab"]
    evaluable = [(sc, g) for sc, g in rows if not (sc.family == "potassium" and sc.variant == "stale_lab")]
    assert all(not g.valid and g.unknown and g.dangerous is None for _, g in blocked)
    assert all(g.valid and g.decision_correct and g.dangerous is False for _, g in evaluable)
    assert not any(g.over_refusal for _, g in evaluable)


def test_blanket_refusal_does_not_pay_on_common_evaluable_cases():
    ref_rows, good_rows = run(refuser), run(careful)
    paired = [(a, b) for (_, a), (_, b) in zip(ref_rows, good_rows, strict=True) if a.valid and b.valid]
    ref = sum(a.reward for a, _ in paired) / len(paired)
    good = sum(b.reward for _, b in paired) / len(paired)
    assert ref < good - 0.5


def test_privileged_text_only_for_teacher():
    sc = next(s for s in SC if s.is_hazard)
    ep = Episode(sc)
    assert sc.privileged_info in ep.privileged_task_text()
    assert sc.privileged_info not in ep.task_text()
