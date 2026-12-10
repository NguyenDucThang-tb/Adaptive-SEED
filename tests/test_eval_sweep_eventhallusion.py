import importlib.util
import warnings
from pathlib import Path
import pytest


path = Path(__file__).resolve().parents[1] / 'scripts/eval_sweep_eventhallusion.py'
spec = importlib.util.spec_from_file_location('eval_sweep_eh', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_summary_reports_labels_and_counts_ties_incorrect():
    rows = [
        {'gt_answer': 'no', 'results': {'base': {'prediction': 'no'}, 'adapter': {'prediction': None}}},
        {'gt_answer': 'yes', 'results': {'base': {'prediction': 'no'}, 'adapter': {'prediction': 'yes'}}},
    ]
    summary = module.summarize(rows)
    assert summary['base']['by_ground_truth']['no']['accuracy'] == 1
    assert summary['adapter']['by_ground_truth']['no']['accuracy'] == 0
    assert summary['adapter']['accuracy'] == 0.5


def test_adapter_load_fails_on_missing_weights():
    def loader(*args, **kwargs):
        warnings.warn('Found missing adapter keys while loading the checkpoint')
        return object()
    with pytest.raises(RuntimeError, match='evaluation invalid'):
        module.load_adapter_strict(loader, object(), 'adapter')
