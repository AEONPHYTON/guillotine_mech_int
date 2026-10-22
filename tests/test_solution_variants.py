"""A mis-spelled lookup silently measures the wrong token (it did, for 'PC'), hence a test."""

from guillomi.solution_variants import SOLUTION_VARIANTS


def test_primary_variant_keeps_the_dataset_spelling():
    primary = SOLUTION_VARIANTS["space_as_written"]
    assert primary("PC") == " PC"          # the one non-lowercase solution of the dataset
    assert primary("chair") == " chair"
    assert SOLUTION_VARIANTS["space_lower"]("PC") == " pc"  # kept only as a sensitivity check
