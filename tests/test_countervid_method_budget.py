import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / 'scripts' / 'train_countervid_adaptive.py'
spec = importlib.util.spec_from_file_location('countervid_train_budget', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_video_opd_epoch0_only_allows_one_pass():
    module.validate_method_steps('video_opd_epoch0', 2, 2)
    with pytest.raises(ValueError, match='TVDF'):
        module.validate_method_steps('video_opd_epoch0', 3, 2)
    module.validate_method_steps('onpolicy_gkd', 3, 2)
