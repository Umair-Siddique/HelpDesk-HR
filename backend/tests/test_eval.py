"""Scoring functions used by eval/assistant_eval.py."""

from eval.assistant_eval import fact_present, load_cases, percentile, results_match


def test_fact_matching_ignores_formatting_but_not_other_numbers():
    assert fact_present("The limit is INR 7,000 per night [1].", "7,000")
    assert fact_present("Up to 7000 rupees", "7,000")
    assert fact_present("Cover of 5 lakh per family", ["5,00,000", "5 lakh"])
    assert not fact_present("You get 100 days", "10")
    assert not fact_present("Version 2.10 applies", "10")


def test_results_match_tolerates_column_order_aliases_and_extra_columns():
    gold = [["Support", 32], ["Testing", 16]]
    assert results_match(gold, [[16, "Testing", 2], [32, "Support", 1]])
    assert results_match([[18.0]], [[18]])
    assert not results_match(gold, [["Support", 32]])  # missing a row
    assert not results_match(gold, [["Support", 30], ["Testing", 16]])  # wrong value


def test_results_match_modes():
    assert results_match([["Engineering"]], [["Engineering", 34], ["Support", 32]], "first_row")
    assert results_match([[1], [2], [3]], [[1], [2]], "subset")
    assert not results_match([[1]], [[1], [2]], "subset")
    gold = [["Amit"], ["Bhavna"]]
    assert results_match(gold, [["Amit", "2026-02-01"], ["Amit", "2026-03-01"], ["Bhavna", "2026-04-01"]], "same_set")
    assert not results_match(gold, [["Amit", "x"]], "same_set")


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([], 0.9) is None


def test_dataset_is_well_formed():
    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases)
    assert {c["cat"] for c in cases} >= {"policy", "data", "both", "action", "memory", "adversarial", "not_found"}
    assert all("user" in c and "q" in c for c in cases)
