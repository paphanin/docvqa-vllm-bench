from .files import keyed
from .upstream.docvqa import anls_compute, hit_calculate


def score(expected, predictions):
    manifest, observed = keyed(expected), keyed(predictions)
    extra = observed.keys() - manifest.keys()
    if extra:
        raise ValueError(f"unexpected prediction IDs: {sorted(extra)}")
    result = []
    for key, item in manifest.items():
        pred = observed.get(key, {})
        answer = pred.get("answer")
        answer = "" if answer is None else answer
        if not isinstance(answer, str):
            raise ValueError(f"non-text prediction for {key}")
        refs = item["answers"]
        if not isinstance(refs, list) or not refs or not all(isinstance(r, str) and r.strip() for r in refs):
            raise ValueError(f"invalid reference aliases for {key}")
        distances = [anls_compute(ref, answer) for ref in refs]
        anls = float(hit_calculate([{"match": distances}], "DocVQA_VAL")[0])
        em = float(any(answer.strip().lower() == ref.strip().lower() for ref in refs))
        status = pred.get("status", "missing")
        valid = status == "completed" and bool(answer.strip())
        result.append({"sample_id": key, "source_group": item.get("source_group"),
                       "status": status, "answer": answer, "references": refs,
                       "distances": distances, "text_anls": anls, "text_em": em,
                       "outcome_anls": anls if valid else 0.0, "outcome_em": em if valid else 0.0})
    return result


def sanity():
    cases = [
        ("exact", ["AC-140"], "AC-140", "completed", 1., 1.),
        ("alternate", ["UCSF", "San Francisco"], "San Francisco", "completed", 1., 1.),
        ("case", ["Blue"], "BLUE", "completed", 1., 1.),
        ("outer whitespace", ["  New York"], "New York", "completed", 1., 1.),
        ("internal whitespace", ["New York"], "new  YORK", "completed", 1., 0.),
        ("digit", ["1234"], "1235", "completed", .75, 0.),
        ("unrelated", ["9999"], "abcd", "completed", 0., 0.),
        ("inclusive cutoff", ["abcd"], "abXY", "completed", .5, 0.),
        ("below cutoff", ["abcde"], "abXYZ", "completed", 0., 0.),
        ("empty", ["real"], "", "empty", 0., 0.),
        ("missing", ["nan"], None, "missing", 0., 0.),
        ("truncated", ["ABC"], "ABC", "truncated", 1., 1.),
        ("partial error", ["ABC"], "ABC", "failed", 1., 1.),
        ("raw length denominator", ["A   B"], "A C", "completed", .8, 0.),
    ]
    expected = [{"sample_id": key, "answers": refs} for key, refs, *_ in cases]
    observed = [{"sample_id": k, "answer": pred, "status": status}
                for k, _, pred, status, *_ in reversed(cases) if status != "missing"]
    scores = score(expected, observed)
    for case, actual in zip(cases, scores):
        valid = case[3] == "completed"
        target = (case[4], case[5], case[4] if valid else 0., case[5] if valid else 0.)
        if tuple(actual[k] for k in ("text_anls", "text_em", "outcome_anls", "outcome_em")) != target:
            raise AssertionError((case, actual))
    for invalid in [observed + observed[:1], observed + [{"sample_id": "unexpected"}]]:
        try:
            score(expected, invalid)
        except ValueError:
            continue
        raise AssertionError("invalid join accepted")
    return {"cases": scores, "duplicate_rejected": True, "unexpected_rejected": True}
