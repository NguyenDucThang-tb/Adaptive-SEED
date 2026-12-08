"""GPU-side TACT views for Qwen2.5-VL: positive feature hook and BiRefNet foreground.

The hook is registered on the whole ``visual`` module, whose output is in
raster order. Do not hook ``visual.merger`` for Qwen2.5-VL: the merger output
is still in window-attention order (reversed only after the merger), so a
raster foreground mask would be misaligned.
"""
import contextlib
import hashlib
import os
import importlib.util
import sys
from pathlib import Path

import torch

from seed_video.training.tact import binarize_foreground, foreground_grid, positive_enhance


def find_visual(model):
    for name, module in model.named_modules():
        if name.split('.')[-1] == 'visual' and hasattr(module, 'merger'):
            return module
    raise RuntimeError('Could not find the Qwen vision tower (module named "visual" with a merger)')


class VisualEnhancer:
    def __init__(self, model, config):
        self.visual = find_visual(model)
        self.merge = int(getattr(self.visual, 'spatial_merge_size', 2))
        self.config = config
        self.active = False
        self.grid = None
        self.fg = None
        self.stats = {}
        self.handle = self.visual.register_forward_hook(self._hook)

    def _hook(self, module, args, out):
        if not self.active:
            return None
        x = out[0] if isinstance(out, (tuple, list)) else out
        if not torch.is_tensor(x):
            raise RuntimeError(f'Unexpected vision output type: {type(x).__name__}')
        t, h, w = (int(v) for v in self.grid)
        P = (h // self.merge) * (w // self.merge)
        if x.shape[0] != t * P or tuple(self.fg.shape) != (t, P):
            raise RuntimeError(f'visual tokens {tuple(x.shape)} / fg {tuple(self.fg.shape)} do not match grid {(t, h, w)}')
        enhanced, self.stats = positive_enhance(x.view(t, P, -1), self.fg.to(x.device), self.config)
        y = enhanced.to(x.dtype).view_as(x)
        if isinstance(out, tuple):
            return (y,) + tuple(out[1:])
        if isinstance(out, list):
            return [y] + list(out[1:])
        return y

    @contextlib.contextmanager
    def enabled(self, grid, fg):
        self.active, self.grid, self.fg = True, grid, fg
        try:
            yield
        finally:
            self.active, self.grid, self.fg = False, None, None


class Foreground:
    """BiRefNet foreground on the decoded frames, pooled to the merged token grid and cached."""

    def __init__(self, model_id, config, cache_dir, local_files_only=True):
        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation

        self.config = config
        self.model_id = str(model_id)
        self.net = AutoModelForImageSegmentation.from_pretrained(
            model_id, trust_remote_code=True, local_files_only=local_files_only).to('cuda').eval().half()
        self.transform = transforms.Compose([
            transforms.Resize((1024, 1024)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    @torch.no_grad()
    def __call__(self, video_path, frames, grid_thw, merge=2):
        from PIL import Image

        T, Ht, Wt = int(grid_thw[0]), int(grid_thw[1]) // merge, int(grid_thw[2]) // merge
        h, w = frames[0].shape[:2]
        key = hashlib.md5(
            f'{video_path}|{len(frames)}|{h}x{w}|{T}|{Ht}|{Wt}|{self.config.fg_kernel}|'
            f'{self.config.fg_avg_weight}|{self.model_id}'.encode()).hexdigest()
        path = os.path.join(self.cache_dir, key + '.pt')
        if os.path.exists(path):
            grid = torch.load(path, map_location='cpu').float()
        else:
            images = [Image.fromarray(frame) for frame in frames]
            preds = []
            for start in range(0, len(images), 4):
                batch = torch.stack([self.transform(im) for im in images[start:start + 4]]).to('cuda').half()
                pred = self.net(batch)
                pred = pred[-1] if isinstance(pred, (list, tuple)) else pred
                preds.append(pred.sigmoid().float()[:, 0].cpu())
            # Round to the cached fp16 values so fresh and cached masks threshold identically.
            grid = foreground_grid(torch.cat(preds), T, Ht, Wt, self.config).half()
            temporary = f'{path}.tmp.{os.getpid()}'
            torch.save(grid, temporary)
            os.replace(temporary, path)
            grid = grid.float()
        return binarize_foreground(grid, self.config)


def load_benchmark_forse(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location('seed_benchmark_forse', path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot load FoRSE: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class BenchmarkFoRSEEnhancer(VisualEnhancer):
    def __init__(self, model, module, config):
        self.module = module
        super().__init__(model, config)

    def _hook(self, module, args, out):
        if not self.active:
            return None
        x = out[0] if isinstance(out, (tuple, list)) else out
        if not torch.is_tensor(x):
            raise RuntimeError(f'Unexpected vision output type: {type(x).__name__}')
        t, h, w = (int(v) for v in self.grid)
        p = (h // self.merge) * (w // self.merge)
        if x.shape[0] != t * p or tuple(self.fg.shape) != (t, p):
            raise RuntimeError('FoRSE visual tokens do not match foreground grid')
        enhanced, self.stats = self.module.enhance_visual_embeddings(
            x.reshape(t, p, -1).float(), self.fg.to(device=x.device, dtype=torch.float32),
            self.config, torch)
        self.stats['hook_applied'] = 1
        y = enhanced.to(x.dtype).view_as(x)
        if isinstance(out, tuple):
            return (y,) + out[1:]
        if isinstance(out, list):
            return [y] + out[1:]
        return y


class BenchmarkFoRSEForeground:
    def __init__(self, module, model_id, config):
        self.module, self.config = module, config
        self.net, self.transform = module.ensure_birefnet_loaded({}, model_id, 'cuda', torch)

    def __call__(self, video_path, frames, grid_thw, merge=2):
        t, h, w = map(int, grid_thw)
        if h % merge or w % merge:
            raise ValueError('FoRSE grid incompatible with spatial merge')
        return self.module.compute_birefnet_foreground(
            frames, t, h // merge, w // merge, self.net, self.transform, torch, 'cuda',
            thr=self.config.foreground_threshold, kernel=self.config.foreground_morph_kernel,
            batch_size=self.config.birefnet_batch_size, temporal_stride=2)
