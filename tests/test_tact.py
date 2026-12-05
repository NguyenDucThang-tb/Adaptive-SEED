import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from seed_video.training.countervid_checkpoint import load_checkpoint, save_checkpoint
from seed_video.training.tact import (
    TactConfig, answer_groups, binarize_foreground, branch_mask, content_groups, cosine_warmup_factor,
    foreground_grid, positive_enhance, selection_audit, tact_loss, tact_target)


class FakeTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def convert_ids_to_tokens(self, i):
        return self.pieces[i]

    def decode(self, ids):
        return ''.join(self.pieces[i] for i in ids).replace('Ġ', ' ')


PIECES = ['ĠA', 'Ġman', 'Ġis', 'Ġopen', 'ing', 'Ġthe', 'Ġdoor', '.']


def test_content_groups_merge_subwords_and_drop_stopwords():
    tok = FakeTokenizer(PIECES)
    assert content_groups(tok, range(len(PIECES))) == [[1], [3, 4], [6]]
    groups, short = answer_groups(tok, range(len(PIECES)))
    assert not short and groups == [[1], [3, 4], [6]]


def test_short_answer_falls_back_to_alphanumeric_tokens():
    tok = FakeTokenizer(['2', ',', '1', ',', '3'])  # order-list answer "2,1,3": no content word
    groups, short = answer_groups(tok, range(5))
    assert short and groups == [[0], [2], [4]]


def one_hot_logits(winners, vocab=6, high=5.0):
    z = torch.zeros(len(winners), vocab)
    for row, token in enumerate(winners):
        z[row, token] = high
    return z


def test_branch_mask_requires_argmax_change_plausibility_and_top_fraction():
    config = TactConfig(select_frac=0.25, plaus_alpha=0.1)
    zo = one_hot_logits([0, 1, 2, 3], high=2.0)
    zo[:, 5] = 1.5  # plausible alternative everywhere
    zb = zo.clone()
    zb[1, 5] = 4.0  # flips position 1 to a plausible token (larger JSD)
    zb[2, 5] = 2.5  # flips position 2 (smaller JSD)
    groups = [[0], [1], [2], [3]]
    mask, _ = branch_mask(zo, zb, groups, config)
    assert mask.tolist() == [False, True, False, False]  # k = ceil(0.25 * 4) = 1, largest JSD
    mask_all, _ = branch_mask(zo, zb, groups, TactConfig(select_frac=1.0))
    assert mask_all.tolist() == [False, True, True, False]  # unchanged argmax never selected
    implausible = zo.clone()
    implausible[1, 4] = 9.0  # new argmax: prob ratio exp(-2) under zo
    mask_none, _ = branch_mask(zo, implausible, [[1]], TactConfig(select_frac=1.0, plaus_alpha=0.5))
    assert not mask_none.any()


def test_tact_target_composition_and_weights():
    config = TactConfig(select_frac=1.0)
    zo = torch.zeros(5, 7)
    zo[:, 0] = 1.0
    zp = zo.clone()
    zp[1, 2] = 3.0  # positive flips position 1
    zn = zo.clone()
    zn[3, 4] = -3.0  # 2*zo - zn flips position 3 to token 4
    groups = [[0], [1], [2], [3]]  # position 4 plays <|im_end|> and is never grouped
    target, info = tact_target(zo, zp, zn, groups, config)
    assert info['sel_p'] == 1 and info['sel_n'] == 1
    assert info['ap'] + info['an'] == pytest.approx(1.0)
    assert torch.allclose(target[4], zo[4])
    assert torch.allclose(target[1], zo[1] + info['ap'] * (zp[1] - zo[1]))
    assert torch.allclose(target[3], zo[3] + info['an'] * (zo[3] - zn[3]))


def test_tact_target_without_selection_is_base():
    zo = torch.randn(3, 5)
    target, info = tact_target(zo, zo.clone(), zo.clone(), [[0], [1]], TactConfig())
    assert torch.equal(target, zo)
    assert info['ap'] == info['an'] == 0.0 and info['any_sel'] == 0


def test_selection_audit_counts_fix_and_break():
    zo = one_hot_logits([0, 1, 2])
    zb = one_hot_logits([3, 4, 2])
    labels = torch.tensor([3, 1, 2])
    audit = selection_audit(zo, zb, torch.tensor([True, True, True]), labels)
    assert audit == dict(changed=2, fix=1, fix_none=0, breaks=1)


def test_tact_loss_detaches_target_and_vanishes_at_target():
    student = torch.randn(4, 6, requires_grad=True)
    target = torch.randn(4, 6, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3])
    loss, parts = tact_loss(student, target, labels, lambda_ce=0.1)
    loss.backward()
    assert student.grad.abs().sum() > 0 and target.grad is None
    _, same = tact_loss(target.detach(), target.detach(), labels)
    assert same['kd'].item() == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        tact_loss(student, target, torch.tensor([0, 1, 2, 6]))


def test_positive_enhance_matches_notebook_formula():
    config = TactConfig(pos_token_frac=0.5)
    torch.manual_seed(1)
    V = torch.randn(3, 4, 8)
    f = torch.tensor([[1., 1., 0., 0.], [1., 1., 1., 1.], [0., 0., 0., 0.]])
    out, stats = positive_enhance(V, f, config)
    assert torch.equal(out[2], V[2])  # no foreground -> untouched
    # slice 0: no motion, stable raster order -> first ceil(0.5 * 2) = 1 fg token
    assert not torch.equal(out[0, 0], V[0, 0]) and torch.equal(out[0, 1], V[0, 1])
    expected0 = V[0, 0] * (1 + config.pos_alpha)
    assert torch.allclose(out[0, 0], expected0)
    # slice 1: 2 of 4 fg tokens with largest motion
    motion = (V[1] - V[0]).norm(dim=-1)
    chosen = set(motion.argsort(descending=True)[:2].tolist())
    changed = {p for p in range(4) if not torch.equal(out[1, p], V[1, p])}
    assert changed == chosen
    p = next(iter(chosen))
    g = max(f[1, p], f[0, p])
    e = (V[1, p] - V[0, p]) * g
    e_hat = e / e.norm() * V[1, p].norm()
    expected = V[1, p] * (1 + config.pos_alpha * f[1, p] + config.pos_alpha_s * f[0, p] * f[1, p]) \
        + config.pos_beta * g * e_hat
    assert torch.allclose(out[1, p], expected, atol=1e-5)
    assert stats['sel_frac'] == pytest.approx(3 / 12)


def test_foreground_grid_pairs_frames_closes_holes_and_thresholds():
    config = TactConfig(fg_kernel=3, fg_avg_weight=1.0, fg_thr=0.5)
    preds = torch.zeros(4, 8, 8)
    preds[0, :4, :4] = 1.0
    preds[0, 1, 1] = 0.0  # hole closed by the 3x3 closing
    preds[3, 4:, 4:] = 1.0  # second frame of pair 1
    grid = foreground_grid(preds, 2, 2, 2, config)
    assert grid.shape == (2, 2, 2)
    assert grid[0, 0, 0].item() == pytest.approx(1.0)
    assert grid[1, 1, 1].item() == pytest.approx(1.0)
    mask = binarize_foreground(grid, config)
    assert mask.tolist() == [[1., 0., 0., 0.], [0., 0., 0., 1.]]


def test_cosine_warmup_factor():
    assert cosine_warmup_factor(0, 100) == pytest.approx(0.2 * 0.5 * (1 + math.cos(0)))
    assert cosine_warmup_factor(4, 100) == pytest.approx(0.5 * (1 + math.cos(math.pi * 4 / 100)))
    assert cosine_warmup_factor(100, 100) == pytest.approx(0.0, abs=1e-12)


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        TactConfig(select_frac=0)
    with pytest.raises(ValueError):
        TactConfig(fg_kernel=4)


def test_checkpoint_restores_scheduler(tmp_path):
    param = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: cosine_warmup_factor(s, 10))
    for _ in range(3):
        optimizer.step()
        scheduler.step()
    config = {'max_steps': 10}
    path = tmp_path / 'c.pt'
    save_checkpoint(path, config=config, step=3, adapter={}, optimizer=optimizer, scheduler=scheduler)
    lr = optimizer.param_groups[0]['lr']
    new_opt = torch.optim.AdamW([param], lr=0.1)
    new_sched = torch.optim.lr_scheduler.LambdaLR(new_opt, lambda s: cosine_warmup_factor(s, 10))
    assert load_checkpoint(path, config=config, optimizer=new_opt, scheduler=new_sched,
                           set_adapter=lambda a: None) == 3
    assert new_opt.param_groups[0]['lr'] == pytest.approx(lr)
    with pytest.raises(ValueError, match='scheduler'):
        load_checkpoint(path, config=config, optimizer=new_opt, set_adapter=lambda a: None)


def _load_script(name):
    path = Path(__file__).resolve().parents[1] / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_margin_eval_summary_and_diagnose_summary():
    evaluator = _load_script('eval_countervid_margin')
    rows = [dict(base_nll_pos=1.0, base_nll_neg=1.5, base_margin=0.5, base_tok_acc=0.5,
                 adapter_nll_pos=1.1, adapter_nll_neg=2.1, adapter_margin=1.0, adapter_tok_acc=0.4),
            dict(base_nll_pos=1.0, base_nll_neg=0.8, base_margin=-0.2, base_tok_acc=0.5,
                 adapter_nll_pos=1.0, adapter_nll_neg=0.7, adapter_margin=-0.3, adapter_tok_acc=0.6)]
    summary = evaluator.summarize(rows, ('base', 'adapter'))
    assert summary['base']['margin_pos_rate'] == 0.5
    assert summary['paired']['wins'] == 1 and summary['paired']['losses'] == 1
    assert summary['paired']['mean_delta_margin'] == pytest.approx(0.2)
    trainer = _load_script('train_countervid_adaptive')
    stats = trainer.summarize_stats([dict(id='a', an=0.0, sel_n=0), dict(id='b', an=1.0, sel_n=2)])
    assert stats['an']['mean'] == 0.5 and stats['sel_n']['max'] == 2 and 'id' not in stats
