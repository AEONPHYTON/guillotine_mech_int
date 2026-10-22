"""Tests for the scoring functions: the pilot's verdicts (gate, emergence layer,
solution log-prob) rest on them, and an off-by-one here would be invisible in the output."""

import numpy as np
import pytest

from guillomi.scoring import (emergence_layer, gate_h1, junk_mass, junk_token_mask,
                              log_softmax, rank_of_token, sequence_logprob)


def test_rank_is_one_based_and_ties_favour_the_token():
    logits = np.array([0.1, 5.0, 3.0, 3.0])
    assert rank_of_token(logits, 1) == 1
    assert rank_of_token(logits, 2) == 2
    assert rank_of_token(logits, 3) == 2  # tie with token 2: nobody is strictly above it except token 1
    assert rank_of_token(logits, 0) == 4


def test_log_softmax_is_stable_and_normalised():
    lp = log_softmax(np.array([1000.0, 1001.0, 999.0]))
    assert np.isclose(np.exp(lp).sum(), 1.0)
    assert np.all(np.isfinite(lp))


def test_sequence_logprob_uses_the_logits_that_predict_each_token():
    # step 0 strongly predicts token 2, step 1 strongly predicts token 0
    step_logits = np.array([[0.0, 0.0, 20.0], [20.0, 0.0, 0.0]])
    good = sequence_logprob(step_logits, [2, 0])
    shifted = sequence_logprob(step_logits, [0, 2])  # what an off-by-one would score
    assert good > -1e-6
    assert shifted < -30


def test_emergence_requires_staying_in_top_k():
    ranks = [900, 4, 700, 3, 2, 1]  # in top-5 at layer 1, out at layer 2, back from layer 3
    assert emergence_layer(ranks, k=5) == 3
    assert emergence_layer([1, 1, 1], k=5) == 0
    assert emergence_layer([1, 2, 30], k=5) is None  # not in top-k at the last layer


def test_junk_mask_flags_whitespace_digits_punctuation_only():
    mask = junk_token_mask(["▁", " ", "\n\n", "1000", "0x", "...", " chair", "Answer", "▁pet"])
    assert mask.tolist() == [True, True, True, True, False, True, False, False, False]  # '0x' has a letter


def test_junk_mass_sums_probability_on_masked_tokens():
    logits = np.array([10.0, 10.0, -50.0])
    assert np.isclose(junk_mass(logits, np.array([True, False, False])), 0.5)


def test_gate_h1_threshold():
    ranks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert gate_h1(ranks, k=5, min_fraction=0.5)["passed"] is True
    assert gate_h1(ranks, k=5, min_fraction=0.8)["passed"] is False
    assert gate_h1([], k=5)["passed"] is False
