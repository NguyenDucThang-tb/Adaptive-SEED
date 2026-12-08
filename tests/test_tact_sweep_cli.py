import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/train_countervid_adaptive.py'


def test_sweep_arguments_and_invalid_weight():
    help_result = subprocess.run([sys.executable, str(SCRIPT), '--help'], capture_output=True, text=True)
    assert help_result.returncode == 0
    for option in ('--pos-alpha', '--pos-alpha-s', '--pos-beta'):
        assert option in help_result.stdout
    result = subprocess.run([
        sys.executable, str(SCRIPT), '--data-root', 'unused', '--model', 'unused',
        '--output', 'unused', '--pos-beta', 'nan',
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'finite and nonnegative' in result.stderr


def test_benchmark_backend_requires_implementation():
    result = subprocess.run([
        sys.executable, str(SCRIPT), '--data-root', 'unused', '--model', 'unused',
        '--output', 'unused', '--method', 'tact', '--preference-signal', 'visual',
        '--positive-backend', 'benchmark_forse',
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert '--forse-implementation' in result.stderr
