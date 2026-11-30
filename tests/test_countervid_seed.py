import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from seed_video.training.countervid_seed import confidence_betas


def test_confidence_groups_and_ties():
    result, cuts = confidence_betas({'a': -4., 'b': -3., 'c': -2., 'd': -1.})
    assert result == {'a': 1.1, 'b': 0.8, 'c': 0.6, 'd': 0.4}
    assert cuts == pytest.approx([-3.25, -2.5, -1.75])
    tied, _ = confidence_betas({'a': -1., 'b': -1.})
    assert tied['a'] == tied['b']


@pytest.mark.parametrize('values', [{}, {'a': float('nan')}])
def test_confidence_rejects_missing_or_nonfinite(values):
    with pytest.raises(ValueError):
        confidence_betas(values)
