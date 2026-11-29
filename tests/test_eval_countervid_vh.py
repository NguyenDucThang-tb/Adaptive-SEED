import importlib.util
import json
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / 'scripts' / 'eval_countervid_vh.py'
spec = importlib.util.spec_from_file_location('eval_countervid_vh', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_pair_loading_and_metrics(tmp_path):
    folder = tmp_path / 'temporal'
    folder.mkdir()
    (folder / 'v.mp4').touch()
    pair = {'basic': {'video': 'v.mp4', 'question': 'a?', 'answer': 'yes'},
            'hallucination': {'video': 'v.mp4', 'question': 'b?', 'answer': 'no'}}
    (folder / 'temporal.json').write_text(json.dumps([pair, pair]))
    rows = module.read_pairs(tmp_path, ['TPH'])
    assert len(rows) == 2
    for row in rows:
        row['base_prediction'] = row['answer']
        row['adaptive_prediction'] = 'yes'
    result = module.summarize(rows)['TPH']
    assert result['base']['pair_accuracy'] == 1
    assert result['adaptive']['accuracy'] == 0.5
    assert result['adaptive']['pair_accuracy'] == 0
    base_only = module.summarize(rows, ('base',))['TPH']
    assert 'adaptive' not in base_only
    assert base_only['base']['pair_accuracy'] == 1
    with pytest.raises(ValueError):
        module.summarize(rows[:1])


@pytest.mark.parametrize(('text', 'expected'), [
    ('Yes, the person acts.', 'yes'), ('yes', 'yes'), ('No, not shown.', 'no'),
    ('answer: **YES**.', 'yes'), ('No one appears.', 'no'),
    ('', 'invalid'), ('The answer is yes.', 'invalid'),
    ('Yes, but no person is visible.', 'invalid'), ('yesterday', 'invalid'),
])
def test_generate_parser(text, expected):
    assert module.parse_generated_answer(text) == expected


def test_invalid_counts_as_incorrect_for_question_and_pair():
    rows = [dict(task='TPH', pair_id='TPH/0', role='basic', answer='yes', base_prediction='yes'),
            dict(task='TPH', pair_id='TPH/0', role='hallucination', answer='no', base_prediction='invalid')]
    result = module.summarize(rows, ('base',), include_invalid=True)['TPH']['base']
    assert result == dict(correct=1, accuracy=0.5, pair_correct=0, pair_accuracy=0,
                          invalid_answers=1)
