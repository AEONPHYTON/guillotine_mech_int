"""The definition of 'answer' decides every number in the answers table, so it is pinned here."""

import pandas as pd

from guillomi.answers import NEWLINE_FIRST, extract_answer


def test_extract_answer_cases():
    s = pd.Series([" building\n\nClues", " city\n\nClues:", "\n\nClues", " ", " chair, chair, chair",
                   " government building\n\nCl", "PC\nx"])
    assert extract_answer(s).tolist() == ["building", "city", NEWLINE_FIRST, NEWLINE_FIRST,
                                          "chair, chair, chair", "government building", "PC"]
