from types import SimpleNamespace

import pytest
import torch

from seed_video.models.tact_views import BenchmarkFoRSEEnhancer


def test_forse_hook_is_scoped_and_checks_grid():
    class Visual(torch.nn.Module):
        spatial_merge_size = 2

        def __init__(self):
            super().__init__()
            self.merger = torch.nn.Identity()

        def forward(self, x):
            return x

    model = torch.nn.Module()
    model.visual = Visual()
    calls = []

    def enhance(x, fg, config, torch_module):
        calls.append((x.shape, fg.shape))
        return x + 1, {}

    enhancer = BenchmarkFoRSEEnhancer(model, SimpleNamespace(enhance_visual_embeddings=enhance), object())
    x = torch.zeros(8, 3)
    assert torch.equal(model.visual(x), x)
    with enhancer.enabled([2, 4, 4], torch.ones(2, 4)):
        assert torch.equal(model.visual(x), x + 1)
        assert enhancer.stats['hook_applied'] == 1
    assert len(calls) == 1
    with enhancer.enabled([2, 4, 4], torch.ones(1, 4)):
        with pytest.raises(RuntimeError, match='foreground grid'):
            model.visual(x)
    assert torch.equal(model.visual(x), x)
