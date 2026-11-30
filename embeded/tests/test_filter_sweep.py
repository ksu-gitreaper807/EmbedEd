import copy
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from embeded import filter_sweep as F, negatives as N, settings as S


def test_exact_owner_grid_and_no_extra_seeds():
    grid = F.grid()
    assert len(grid) == 27 and len({c['id'] for c in grid}) == 27
    assert {c['seed'] for c in grid} == {13}
    for strategy in F.STRATEGIES:
        assert {(c['cutoff'], c['skip']) for c in grid if c['strategy'] == strategy} == {
            (j, h) for j in (.3, .4, .5) for h in (0, 10, 20)}


@pytest.mark.parametrize('cutoff', [.3, .4, .5])
@pytest.mark.parametrize('skip', [0, 10, 20])
def test_filter_is_exact_legacy_behavior_and_restores_settings(monkeypatch, cutoff, skip):
    texts = {i: ('alpha beta' if i in (0, 1) else f'other{i} token{i}') for i in range(60)}
    ranked = list(range(1, 45))
    corpus = list(range(1, 60))
    jac = lambda a, b: N._jaccard(texts[a], texts[b])
    # Preserve original reference: F temporarily substitutes N._jaccard internally.
    original_jac = N._jaccard
    jac = lambda a, b: original_jac(texts[a], texts[b])
    previous = (S.C4_JACCARD_MAX, S.C4_SKIP_HEAD, N._jaccard)
    got, stats = F.filter_ranked(0, ranked, {0: {2}}, corpus, 20, cutoff, skip, jac)
    assert (S.C4_JACCARD_MAX, S.C4_SKIP_HEAD, N._jaccard) == previous
    monkeypatch.setattr(S, 'C4_JACCARD_MAX', cutoff)
    monkeypatch.setattr(S, 'C4_SKIP_HEAD', skip)
    expected = N.clean_candidates_filtered(0, ranked, {0: {2}}, set(corpus), corpus,
                                           20, defaultdict(int), texts)
    assert got == expected
    assert 0 not in got and 1 not in got and 2 not in got
    assert all(jac(0, i) < cutoff for i in got)


def test_padding_head_relaxation_is_visible():
    got, stats = F.filter_ranked(0, [1, 2, 3], {}, [1, 2, 3, 4, 5], 3,
                               .3, 20, lambda a, b: 0)
    assert got == [1, 2, 3]
    assert stats['padded'] == 3
    assert stats['skipped_reintroduced_by_legacy_padding'] == 3


def test_short_negative_supply_refused():
    with pytest.raises(ValueError, match='exactly k'):
        F.filter_ranked(0, [1], {}, [1], 20, .3, 0, lambda a, b: 0)


def test_threshold_groups_ties_and_replays_actual_f1():
    from embeded.evaluate import precision_recall_f1
    scores = np.array([1., 1., 1., .5], dtype=np.float32)
    labels = np.array([1, 0, 0, 1])
    threshold = F.select_threshold(scores, labels)
    assert threshold == .5
    assert precision_recall_f1(scores, labels, threshold)['f1'] == .6667


def test_validation_selection_requires_complete_grid_and_ignores_test():
    rows = [{'config': c, 'validation': {'valid': {'tp': 8, 'fp': 2, 'fn': 2},
             'valid_map_at_r': .7}, 'test_f1': 1.0} for c in F.grid()]
    winner = F.choose_winners(rows)
    changed = copy.deepcopy(rows)
    for row in changed:
        row['test_f1'] = np.random.default_rng(13).random()
    assert F.choose_winners(changed) == winner
    with pytest.raises(ValueError, match='entire 27'):
        F.choose_winners(rows[:-1])
    # Validation changes, not test changes, can change the selected setting.
    changed[-1]['validation']['valid'] = {'tp': 10, 'fp': 0, 'fn': 0}
    assert F.choose_winners(changed)['semantic'] == changed[-1]['config']['id']
