"""TACT teacher target and loss for free-form answers (CounterVid).

Port of ``distill_arms.py`` from ``tact_vs_seed_vs_kd_colab.ipynb``:

    t = z_o + a_p * M_p * (z_p - z_o) + a_n * M_n * (z_o - z_n)

* z_o: frozen base on the chosen video V+.
* z_p: frozen base on V+ with foreground/motion feature enhancement (positive).
* z_n: frozen base on the counterfactual video V- (negative).
* M_p, M_n: content-word selector. A word group is a candidate when one of its
  tokens changes argmax after the fixed shift (a=1) and the new argmax is
  plausible under z_o; the top ``select_frac`` of groups by JSD are kept.
* a_p + a_n = 1, proportional to the mean JSD on each final mask.
* DenseKD: reverse KL on every answer position (unselected -> target z_o)
  plus ``lambda_ce`` * CE.

Pure torch; importing this module has no GPU or I/O side effects.
"""
import math
import re
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

STOPWORDS = frozenset("""a an the and or but if of to in on at by for with from as is are was were be been being it its this that
these those there here then than so such very can could will would should do does did has have had not
he she they we you i his her their our your them him us me my mine also just into onto over under up down out
about after before while when where which who whom what how all any some each other more most own same only""".split())

_WORD_PREFIXES = ('Ġ', '▁', 'Ċ')


@dataclass(frozen=True)
class TactConfig:
    select_frac: float = 0.25
    plaus_alpha: float = 0.1
    min_jsd: float = 0.0
    pos_alpha: float = 0.8
    pos_alpha_s: float = 0.8
    pos_beta: float = 0.4
    pos_token_frac: float = 0.25
    fg_thr: float = 0.15
    fg_kernel: int = 5
    fg_avg_weight: float = 0.7
    lambda_ce: float = 0.1

    def __post_init__(self):
        values = asdict(self)
        if not all(math.isfinite(float(v)) for v in values.values()):
            raise ValueError('TACT hyperparameters must be finite')
        for name in ('select_frac', 'pos_token_frac'):
            if not 0 < values[name] <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        for name in ('plaus_alpha', 'fg_thr', 'fg_avg_weight'):
            if not 0 <= values[name] <= 1:
                raise ValueError(f'{name} must be in [0, 1]')
        if self.min_jsd < 0 or self.lambda_ce < 0:
            raise ValueError('min_jsd and lambda_ce must be nonnegative')
        if self.fg_kernel < 0 or (self.fg_kernel > 1 and self.fg_kernel % 2 == 0):
            raise ValueError('fg_kernel must be 0, 1, or an odd integer')

    def to_dict(self):
        return asdict(self)


def seq_jsd(p_logits, q_logits):
    """Per-position Jensen-Shannon divergence (nats) between two logit rows."""
    p, q = p_logits.float().softmax(-1), q_logits.float().softmax(-1)
    m = (0.5 * (p + q)).clamp_min(1e-10)
    return 0.5 * ((p * (p.clamp_min(1e-10).log() - m.log())).sum(-1)
                  + (q * (q.clamp_min(1e-10).log() - m.log())).sum(-1))


def content_groups(tokenizer, ids):
    """Merge subwords into words; keep alphabetic non-stopwords. Returns lists of positions."""
    ids = [int(i) for i in ids]
    pieces = [tokenizer.convert_ids_to_tokens(i) for i in ids]
    is_word = [bool(re.search(r'[A-Za-z]', piece.lstrip('ĠĊ▁'))) for piece in pieces]
    groups, current = [], []
    for j, piece in enumerate(pieces):
        starts = j == 0 or piece.startswith(_WORD_PREFIXES) or is_word[j] != is_word[j - 1]
        if starts and current:
            groups.append(current)
            current = []
        current.append(j)
    if current:
        groups.append(current)
    kept = []
    for group in groups:
        word = tokenizer.decode([ids[j] for j in group]).strip().lower()
        if re.fullmatch(r"[a-z]+(?:[-'][a-z]+)*", word) and word not in STOPWORDS:
            kept.append(group)
    return kept


def answer_groups(tokenizer, ids):
    """Content groups, or per alphanumeric token for short answers (MC letter, order list)."""
    groups = content_groups(tokenizer, ids)
    if groups:
        return groups, False
    ids = [int(i) for i in ids]
    return [[j] for j, i in enumerate(ids) if re.search(r'[A-Za-z0-9]', tokenizer.decode([i]))], True


def branch_mask(zo, zb, groups, config):
    """zb is the branch shifted with fixed coefficient 1. Returns (mask[n], jsd[n])."""
    if zo.ndim != 2 or zo.shape != zb.shape:
        raise ValueError('branch logits must be [tokens, vocab] with matching shapes')
    po = zo.float().softmax(-1)
    before, after = zo.argmax(-1), zb.argmax(-1)
    plausible = po.gather(1, after[:, None])[:, 0] >= config.plaus_alpha * po.max(-1).values
    eligible = before.ne(after) & plausible
    js = seq_jsd(zo, zb)
    candidates = []
    for gi, group in enumerate(groups):
        index = torch.tensor(group, device=zo.device, dtype=torch.long)
        if eligible[index].any():
            candidates.append((js[index].max().item(), gi))
    k = math.ceil(config.select_frac * len(groups)) if groups else 0
    mask = torch.zeros(zo.shape[0], dtype=torch.bool, device=zo.device)
    for value, gi in sorted(candidates, reverse=True)[:k]:
        if value > config.min_jsd:
            mask[groups[gi]] = True
    return mask, js


def selection_audit(zo, zb, mask, labels):
    """Among selected positions whose argmax changed: how many move toward/away from the label."""
    before, after = zo.argmax(-1), zb.argmax(-1)
    changed = mask & before.ne(after)
    labels = labels.to(zo.device)
    return dict(changed=int(changed.sum()),
                fix=int((changed & before.ne(labels) & after.eq(labels)).sum()),
                fix_none=int((changed & before.ne(labels) & after.ne(labels)).sum()),
                breaks=int((changed & before.eq(labels)).sum()))


def tact_target(zo, zp, zn, groups, config, labels=None):
    """TACT target logits [n, V] and diagnostics. All inputs come from the frozen base."""
    if not (zo.shape == zp.shape == zn.shape) or zo.ndim != 2:
        raise ValueError('zo, zp and zn must be [tokens, vocab] with matching shapes')
    zo, zp, zn = zo.float(), zp.float(), zn.float()
    neg_shift = 2 * zo - zn
    mp, jp = branch_mask(zo, zp, groups, config)
    mn, jn = branch_mask(zo, neg_shift, groups, config)
    dp = jp[mp].mean().item() if mp.any() else 0.0
    dn = jn[mn].mean().item() if mn.any() else 0.0
    total = dp + dn
    ap, an = (dp / total, dn / total) if total > 0 else (0.0, 0.0)
    target = zo + ap * mp[:, None] * (zp - zo) + an * mn[:, None] * (zo - zn)
    if not torch.isfinite(target).all():
        raise FloatingPointError('Non-finite TACT target')
    info = dict(ap=ap, an=an, sel_p=int(mp.sum()), sel_n=int(mn.sum()), n_groups=len(groups),
                any_sel=int(bool(mp.any() or mn.any())), jsd_target=seq_jsd(zo, target).mean().item(),
                jsd_op=seq_jsd(zo, zp).mean().item(), jsd_on=seq_jsd(zo, zn).mean().item())
    if labels is not None:
        for name, shifted, mask in (('pos', zp, mp), ('neg', neg_shift, mn)):
            info.update({f'{name}_{k}': v for k, v in selection_audit(zo, shifted, mask, labels).items()})
        info['base_tok_acc'] = (zo.argmax(-1) == labels.to(zo.device)).float().mean().item()
        info['target_tok_acc'] = (target.argmax(-1) == labels.to(zo.device)).float().mean().item()
    return target, info


def tact_loss(student, target, labels, lambda_ce=0.1):
    """Reverse KL(student || target) on every answer position + lambda_ce * CE."""
    if student.ndim != 2 or student.shape != target.shape or labels.shape != student.shape[:1]:
        raise ValueError('student/target must be [tokens, vocab] and labels [tokens]')
    if not math.isfinite(lambda_ce) or lambda_ce < 0:
        raise ValueError('lambda_ce must be finite and nonnegative')
    labels = labels.long()
    if (labels < 0).any() or (labels >= student.shape[-1]).any():
        raise ValueError('answer token outside vocabulary')
    log_ps = F.log_softmax(student.float(), -1)
    log_pt = F.log_softmax(target.detach().float(), -1)
    kd = (log_ps.exp() * (log_ps - log_pt)).sum(-1).mean()
    ce = F.cross_entropy(student.float(), labels)
    return kd + lambda_ce * ce, dict(kd=kd.detach(), ce=ce.detach())


def positive_enhance(V, f, config):
    """TACT positive view on merged visual tokens.

    V: [t, P, D] raster-order visual tokens; f: [t, P] binary foreground.
    V^s = V (1 + a f + a_s f_{t-1} f);  V^+ = V^s + b g e_hat with g = max(f_t, f_{t-1}),
    applied only to ceil(frac * #fg) foreground tokens per slice with largest |V_t - V_{t-1}| f_t.
    """
    if V.ndim != 3 or f.shape != V.shape[:2]:
        raise ValueError('V must be [t, P, D] and f [t, P]')
    V, f = V.float(), f.float().to(V.device)
    t = V.shape[0]
    f_prev = torch.zeros_like(f)
    f_prev[1:] = f[:-1]
    g = torch.maximum(f, f_prev)
    diff = torch.zeros_like(V)
    diff[1:] = V[1:] - V[:-1]
    e = diff * g[..., None]
    e_hat = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-6) * V.norm(dim=-1, keepdim=True)
    Vs = V * (1 + config.pos_alpha * f + config.pos_alpha_s * f_prev * f)[..., None]
    Vp = Vs + config.pos_beta * g[..., None] * e_hat
    score = diff.norm(dim=-1) * f
    selected = torch.zeros_like(f, dtype=torch.bool)
    for ti in range(t):
        n_fg = int(f[ti].sum().item())
        if n_fg == 0:
            continue
        k = math.ceil(config.pos_token_frac * n_fg)
        order = torch.sort(score[ti], descending=True, stable=True).indices
        order = order[f[ti, order] > 0][:k]
        selected[ti, order] = True
    out = torch.where(selected[..., None], Vp, V)
    stats = dict(fg_frac=f.mean().item(), sel_frac=selected.float().mean().item(),
                 rel_delta=((out - V).norm() / V.norm().clamp_min(1e-6)).item())
    return out, stats


def _closing(pred, kernel):
    """Grayscale morphological closing with a square kernel (same as cv2 MORPH_CLOSE, odd kernel)."""
    if not kernel or kernel <= 1:
        return pred
    pad = kernel // 2
    x = pred[None, None]
    dilated = F.max_pool2d(x, kernel, stride=1, padding=pad)
    eroded = -F.max_pool2d(-dilated, kernel, stride=1, padding=pad)
    return eroded[0, 0]


def foreground_grid(preds, T, Ht, Wt, config):
    """BiRefNet probabilities [N, H, W] -> soft token grid [T, Ht, Wt].

    Pairwise max over frames (2t, 2t+1) when N == 2T, closing, then
    fg_avg_weight * avg_pool + (1 - fg_avg_weight) * max_pool.
    """
    if preds.ndim != 3 or T < 1:
        raise ValueError('preds must be [N, H, W] and T positive')
    preds = preds.float()
    N = preds.shape[0]
    out = []
    for t in range(T):
        if N == 2 * T:
            pred = torch.maximum(preds[2 * t], preds[2 * t + 1])
        else:
            pred = preds[min(round(t * (N - 1) / max(T - 1, 1)), N - 1)]
        pred = _closing(pred, config.fg_kernel)
        avg = F.adaptive_avg_pool2d(pred[None, None], (Ht, Wt))[0, 0]
        mx = F.adaptive_max_pool2d(pred[None, None], (Ht, Wt))[0, 0]
        out.append((config.fg_avg_weight * avg + (1 - config.fg_avg_weight) * mx).clamp(0, 1))
    return torch.stack(out)


def binarize_foreground(grid, config):
    T, Ht, Wt = grid.shape
    return (grid.float() > config.fg_thr).float().view(T, Ht * Wt)


def cosine_warmup_factor(step, total):
    """LR factor from the notebook: 5% linear warmup then cosine decay."""
    total = max(1, int(total))
    warmup = max(1, int(0.05 * total))
    return min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))
