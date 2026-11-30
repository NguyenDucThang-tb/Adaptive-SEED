import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from seed_video.training.countervid_loss import adaptive_sequence_loss, sequence_distillation_loss, visual_preference_loss, seed_sequence_loss


def test_gain_mask_and_gradient_isolation():
    student = torch.zeros(1, 3, 3, requires_grad=True)
    teacher = torch.tensor([[[3., 0., 0.], [0., 3., 0.], [99., 0., 0.]]], requires_grad=True)
    base = torch.tensor([[[0., 3., 0.], [3., 0., 0.], [0., 99., 0.]]], requires_grad=True)
    labels = torch.tensor([[0, 0, -100]])
    mask = torch.tensor([[1, 1, 0]])
    loss, stats = adaptive_sequence_loss(student, teacher, base, labels, mask)
    loss.backward()
    assert stats['answer_tokens'].item() == 2
    assert stats['mean_weight'].item() == pytest.approx(0.5)
    assert student.grad[0, :2].abs().sum() > 0
    assert student.grad[0, 2].abs().sum() == 0
    assert teacher.grad is None and base.grad is None


def test_empty_mask_and_invalid_token_rejected():
    z = torch.zeros(1, 1, 2)
    with pytest.raises(ValueError, match='at least one'):
        adaptive_sequence_loss(z, z, z, torch.zeros(1, 1), torch.zeros(1, 1))
    with pytest.raises(ValueError, match='vocabulary'):
        adaptive_sequence_loss(z, z, z, torch.full((1, 1), 2), torch.ones(1, 1))


@pytest.mark.parametrize('method', ['sft', 'kd_basic', 'onpolicy_gkd', 'video_opd'])
def test_sequence_methods_mask_and_detach(method):
    student = torch.randn(1, 3, 4, requires_grad=True)
    teacher = torch.randn(1, 3, 4, requires_grad=True)
    loss, _ = sequence_distillation_loss(student, teacher, torch.tensor([[1, 2, -100]]),
                                         torch.tensor([[1, 1, 0]]), method=method)
    loss.backward()
    assert torch.isfinite(loss)
    assert student.grad[0, 2].abs().sum() == 0
    assert teacher.grad is None


def test_visual_preference_detaches_reference_and_moves_correct_direction():
    chosen = torch.zeros(1, 2, 3, requires_grad=True)
    rejected = torch.zeros(1, 2, 3, requires_grad=True)
    ref_chosen = torch.zeros(1, 2, 3, requires_grad=True)
    ref_rejected = torch.zeros(1, 2, 3, requires_grad=True)
    labels = torch.tensor([[1, -100]])
    mask = torch.tensor([[1, 0]])
    loss, stats = visual_preference_loss(chosen, rejected, ref_chosen, ref_rejected, labels, mask)
    assert loss.item() == pytest.approx(0.693147, rel=1e-5)
    assert stats['preference_advantage'].item() == 0
    loss.backward()
    assert chosen.grad[0, 0, 1] < 0
    assert rejected.grad[0, 0, 1] > 0
    assert chosen.grad[0, 1].abs().sum() == 0
    assert rejected.grad[0, 1].abs().sum() == 0
    assert ref_chosen.grad is None and ref_rejected.grad is None


def test_visual_preference_invalid_inputs():
    z = torch.zeros(1, 1, 3)
    with pytest.raises(ValueError, match='positive'):
        visual_preference_loss(z, z, z, z, torch.zeros(1, 1), torch.ones(1, 1), beta=0)
    with pytest.raises(ValueError, match='at least one'):
        visual_preference_loss(z, z, z, z, torch.zeros(1, 1), torch.zeros(1, 1))


def test_seed_sequence_masks_and_detaches_teacher():
    student = torch.randn(1, 2, 4, requires_grad=True)
    teacher = torch.randn(1, 2, 4, requires_grad=True)
    base = torch.randn(1, 2, 4, requires_grad=True)
    loss, info = seed_sequence_loss(student, teacher, base, torch.tensor([[2, -100]]),
                                    torch.tensor([[1, 0]]), beta=0.8)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(info['rkl'])
    assert student.grad[0, 0].abs().sum() > 0
    assert student.grad[0, 1].abs().sum() == 0
    assert teacher.grad is None and base.grad is None


def test_seed_sequence_sampled_targets_are_reproducible():
    z = torch.zeros(1, 2, 3)
    labels = torch.tensor([[0, 1]])
    mask = torch.ones_like(labels)
    a, _ = seed_sequence_loss(z, z, z, labels, mask, beta=0.4, use_teacher_targets=True,
                              generator=torch.Generator().manual_seed(42))
    b, _ = seed_sequence_loss(z, z, z, labels, mask, beta=0.4, use_teacher_targets=True,
                              generator=torch.Generator().manual_seed(42))
    assert torch.equal(a, b)
