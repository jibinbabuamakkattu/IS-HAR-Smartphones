"""Executed checks against the colloquium's verified dataset audit (section 2.1)."""

import numpy as np

EXPECTED_TRAIN_SUBJECTS = {1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25,
                           26, 27, 28, 29, 30}
EXPECTED_TEST_SUBJECTS = {2, 4, 9, 10, 12, 13, 18, 20, 24}

EXPECTED_TRAIN_LABEL_COUNTS = {1: 1226, 2: 1073, 3: 986, 4: 1286, 5: 1374, 6: 1407}
EXPECTED_TEST_LABEL_COUNTS = {1: 496, 2: 471, 3: 420, 4: 491, 5: 532, 6: 537}


def test_shapes(har_data):
    train, test = har_data
    assert train.features.shape == (7352, 561)
    assert test.features.shape == (2947, 561)
    assert train.raw.shape == (7352, 128, 9)
    assert test.raw.shape == (2947, 128, 9)
    assert train.labels.shape == (7352,)
    assert test.labels.shape == (2947,)
    assert train.subjects.shape == (7352,)
    assert test.subjects.shape == (2947,)


def test_subject_sets_match_audit(har_data):
    train, test = har_data
    assert set(np.unique(train.subjects).tolist()) == EXPECTED_TRAIN_SUBJECTS
    assert set(np.unique(test.subjects).tolist()) == EXPECTED_TEST_SUBJECTS


def test_no_subject_overlap(har_data):
    train, test = har_data
    train_subjects = set(np.unique(train.subjects).tolist())
    test_subjects = set(np.unique(test.subjects).tolist())
    assert train_subjects.isdisjoint(test_subjects)


def test_label_counts_match_audit(har_data):
    train, test = har_data
    train_counts = {label: int((train.labels == label).sum()) for label in range(1, 7)}
    test_counts = {label: int((test.labels == label).sum()) for label in range(1, 7)}
    assert train_counts == EXPECTED_TRAIN_LABEL_COUNTS
    assert test_counts == EXPECTED_TEST_LABEL_COUNTS


def test_label_values_in_range(har_data):
    train, test = har_data
    assert set(np.unique(train.labels).tolist()) == {1, 2, 3, 4, 5, 6}
    assert set(np.unique(test.labels).tolist()) == {1, 2, 3, 4, 5, 6}


def test_no_missing_values(har_data):
    train, test = har_data
    for split in (train, test):
        assert np.isfinite(split.features).all()
        assert np.isfinite(split.raw).all()
