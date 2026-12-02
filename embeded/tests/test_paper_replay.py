import numpy as np
import pytest

from scripts.replay_paper_campaign import compare_scores


def test_exact_replay_uses_frozen_threshold_and_inclusive_boundary():
    scores = np.array([.1,.5,.9], dtype=np.float32)
    labels = np.array([0,1,1])
    result = compare_scores(scores,labels,scores.copy(),labels.copy(),.5)
    assert result['changed_decisions'] == 0
    assert result['scores_bitwise_equal']
    assert result['replayed']['f1'] == 1


def test_replay_reports_decision_drift_instead_of_retuning():
    labels = np.array([0,1])
    result = compare_scores(np.array([.7,.4]),labels,np.array([.1,.9]),labels,.5)
    assert result['changed_decisions'] == 2
    assert result['reference']['f1'] == 1
    assert result['replayed']['f1'] == 0
    assert not result['scores_bitwise_equal']


def test_replay_rejects_wrong_labels_and_nonfinite_scores():
    with pytest.raises(ValueError):
        compare_scores(np.array([.1,.9]),np.array([1,0]),np.array([.1,.9]),np.array([0,1]),.5)
    with pytest.raises(ValueError):
        compare_scores(np.array([np.nan]),np.array([1]),np.array([.9]),np.array([1]),.5)
