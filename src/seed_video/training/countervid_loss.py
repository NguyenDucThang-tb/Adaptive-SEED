"""Token-level gain-weighted KD for the 16-frame/8-frame CounterVid variant."""
import math

import torch
import torch.nn.functional as F


def response_mean_logp(logits, labels, mask):
    """Mean answer-token log likelihood per item; excludes prompt and padding."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2] or mask.shape != labels.shape:
        raise ValueError('Invalid response dimensions')
    valid = mask.bool()
    if not valid.any(dim=1).all():
        raise ValueError('Every response must have at least one token')
    if ((labels[valid] < 0) | (labels[valid] >= logits.shape[-1])).any():
        raise ValueError('Answer token outside vocabulary')
    safe_labels = labels.masked_fill(~valid, 0).long()
    token_logp = F.log_softmax(logits.float(), dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logp * valid).sum(dim=-1) / valid.sum(dim=-1)


def visual_preference_loss(chosen, rejected, reference_chosen, reference_rejected, labels, mask, *, beta=0.1):
    """Reference-adjusted pairwise loss using length-normalized response likelihoods."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError('Preference beta must be positive and finite')
    if not (chosen.shape == rejected.shape == reference_chosen.shape == reference_rejected.shape):
        raise ValueError('Preference logits must have matching shapes')
    chosen_logp = response_mean_logp(chosen, labels, mask)
    rejected_logp = response_mean_logp(rejected, labels, mask)
    ref_chosen = response_mean_logp(reference_chosen.detach(), labels, mask)
    ref_rejected = response_mean_logp(reference_rejected.detach(), labels, mask)
    advantage = (chosen_logp - rejected_logp) - (ref_chosen - ref_rejected)
    loss = -F.logsigmoid(beta * advantage).mean()
    return loss, {'preference_loss': loss.detach(),
                  'preference_advantage': advantage.detach().mean(),
                  'student_video_gap': (chosen_logp - rejected_logp).detach().mean(),
                  'reference_video_gap': (ref_chosen - ref_rejected).detach().mean()}


def seed_sequence_loss(student, teacher, base, labels, mask, *, beta, use_teacher_targets=False, generator=None):
    """SEED-style token loss; beta must be calibrated on the train split.

    This operates on full answer sequences and is not the original yes/no SEED.
    The caller supplies a beta computed from frozen train-only confidence bins.
    """
    if not math.isfinite(beta) or beta < 0:
        raise ValueError('beta must be finite and nonnegative')
    if student.ndim != 3 or student.shape != teacher.shape or student.shape != base.shape:
        raise ValueError('logits must have matching [batch, tokens, vocab] shapes')
    if labels.shape != student.shape[:2] or mask.shape != labels.shape:
        raise ValueError('labels and mask must match the logits token dimensions')
    valid = mask.bool()
    if not valid.any():
        raise ValueError('answer mask must contain at least one token')
    targets = labels[valid].long()
    if (targets < 0).any() or (targets >= student.shape[-1]).any():
        raise ValueError('answer token outside vocabulary')
    b = base.detach()[valid].float()
    t = teacher.detach()[valid].float()
    target_logits = b + beta * (t - b)
    student_logp = F.log_softmax(student[valid].float(), -1)
    target_logp = F.log_softmax(target_logits, -1)
    rkl = (student_logp.exp() * (student_logp - target_logp)).sum(-1).mean()
    if use_teacher_targets:
        targets = torch.multinomial(target_logp.exp(), 1, generator=generator).squeeze(-1)
    ce = -student_logp.gather(-1, targets.unsqueeze(-1)).mean()
    return rkl + ce, {'rkl': rkl.detach(), 'ce': ce.detach()}


def sequence_distillation_loss(student, teacher, labels, mask, *, method, temperature=2.0):
    """SFT, forward-KL KD, or on-policy generalized JSD over response tokens."""
    if method not in ('sft', 'kd_basic', 'onpolicy_gkd', 'video_opd'):
        raise ValueError(f'Unsupported method: {method}')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be positive')
    if student.ndim != 3 or labels.shape != student.shape[:2] or mask.shape != labels.shape:
        raise ValueError('Invalid token dimensions')
    valid = mask.bool()
    if not valid.any():
        raise ValueError('answer mask must contain at least one token')
    y = labels[valid].long()
    if (y < 0).any() or (y >= student.shape[-1]).any():
        raise ValueError('answer token outside vocabulary')
    s = student[valid].float()
    ce = F.cross_entropy(s, y)
    if method == 'sft':
        return ce, {'ce': ce.detach(), 'kd': ce.detach().new_zeros(())}
    if teacher is None or teacher.shape != student.shape:
        raise ValueError('Teacher logits must match student logits')
    t = teacher.detach()[valid].float()
    if method == 'kd_basic':
        lt = F.log_softmax(t / temperature, -1)
        ls = F.log_softmax(s / temperature, -1)
        kd = (lt.exp() * (lt - ls)).sum(-1).mean() * temperature ** 2
    elif method == 'onpolicy_gkd':
        ls, lt = F.log_softmax(s, -1), F.log_softmax(t, -1)
        m = torch.logaddexp(ls, lt) - math.log(2)
        kd = (0.5 * (ls.exp() * (ls - m)).sum(-1) +
              0.5 * (lt.exp() * (lt - m)).sum(-1)).mean()
    else:
        ls, lt = F.log_softmax(s, -1), F.log_softmax(t, -1)
        kd = (ls.exp() * (ls - lt)).sum(-1).mean()
    return kd, {'ce': ce.detach(), 'kd': kd.detach()}


def adaptive_sequence_loss(student, teacher, base, labels, mask, *, tau=1.0, kd_weight=1.0):
    """CE plus weighted reverse KL, normalized over answer tokens only.

    Gain is log p_16(y) - log p_8_base(y); unlike the original yes/no
    algorithm this variant does not implement foreground, TCD or pair gates.
    """
    if not math.isfinite(tau) or tau <= 0 or not math.isfinite(kd_weight) or kd_weight < 0:
        raise ValueError('tau must be positive and kd_weight nonnegative')
    if student.ndim != 3 or student.shape != teacher.shape or student.shape != base.shape:
        raise ValueError('logits must have matching [batch, tokens, vocab] shapes')
    if labels.shape != student.shape[:2] or mask.shape != labels.shape:
        raise ValueError('labels and mask must match the logits token dimensions')
    valid = mask.bool()
    if not valid.any():
        raise ValueError('answer mask must contain at least one token')
    y = labels[valid].long()
    if (y < 0).any() or (y >= student.shape[-1]).any():
        raise ValueError('answer token outside vocabulary')
    s = F.log_softmax(student[valid].float(), dim=-1)
    t = F.log_softmax(teacher.detach()[valid].float(), dim=-1)
    b = F.log_softmax(base.detach()[valid].float(), dim=-1)
    gain = (t.gather(-1, y[:, None]) - b.gather(-1, y[:, None])).squeeze(-1)
    weights = (gain / tau).clamp(0, 1)
    ce = -s.gather(-1, y[:, None]).mean()
    reverse_kl = (s.exp() * (s - t)).sum(-1)
    kd = (weights * reverse_kl).mean()
    return ce + kd_weight * kd, {'ce': ce.detach(), 'kd': kd.detach(),
                                  'mean_weight': weights.mean().detach(),
                                  'answer_tokens': valid.sum().detach()}
