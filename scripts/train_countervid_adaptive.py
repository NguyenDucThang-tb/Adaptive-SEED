#!/usr/bin/env python3
"""Experimental CounterVid 16/8-frame token-gain LoRA distillation."""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def validate_method_steps(method, max_steps, sample_count):
    if method == 'video_opd_epoch0' and max_steps > sample_count:
        raise ValueError('video_opd_epoch0 is limited to one pass; TVDF for later epochs is not implemented')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-steps', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-answer-tokens', type=int, default=128)
    parser.add_argument('--size', type=int, default=448)
    parser.add_argument('--method', choices=['sft', 'kd_basic', 'onpolicy_gkd', 'video_opd_epoch0', 'seed_sequence', 'adaptive', 'adaptive_visual_pref'], default='adaptive')
    parser.add_argument('--preference-signal', choices=['textual', 'visual'], default='textual')
    parser.add_argument('--preference-beta', type=float, default=0.1)
    parser.add_argument('--preference-weight', type=float, default=0.1)
    parser.add_argument('--manifest', help='Frozen subset manifest from prepare_countervid_subsets.py')
    parser.add_argument('--subset-size', type=int, help='Subset size within the manifest')
    parser.add_argument('--resume', action='store_true', help='Resume the checkpoint in --output')
    parser.add_argument('--stop-after', type=int, help='Stop after this many steps for resume testing')
    args = parser.parse_args()
    if args.max_steps < 1 or args.max_answer_tokens < 1 or args.size < 1:
        parser.error('step, token, and size limits must be positive')
    if bool(args.manifest) != (args.subset_size is not None):
        parser.error('--manifest and --subset-size must be supplied together')
    if args.stop_after is not None and not 1 <= args.stop_after < args.max_steps:
        parser.error('--stop-after must be between 1 and max-steps minus 1')
    if args.method == 'adaptive_visual_pref' and args.preference_signal != 'visual':
        parser.error('adaptive_visual_pref requires --preference-signal visual')
    if not math.isfinite(args.preference_beta) or args.preference_beta <= 0:
        parser.error('--preference-beta must be finite and positive')
    if not math.isfinite(args.preference_weight) or args.preference_weight < 0:
        parser.error('--preference-weight must be finite and nonnegative')

    import cv2
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from seed_video.data.countervid import load_freeform
    from seed_video.training.countervid_loss import adaptive_sequence_loss, sequence_distillation_loss, visual_preference_loss, seed_sequence_loss
    from seed_video.training.countervid_checkpoint import save_checkpoint, load_checkpoint, atomic_save
    from seed_video.training.countervid_seed import confidence_betas

    if not torch.cuda.is_available():
        raise RuntimeError('This training entry point requires a CUDA GPU')
    items = load_freeform(args.data_root, 'train', args.preference_signal,
                          require_rejected=args.method == 'adaptive_visual_pref')
    if not items:
        raise RuntimeError('No training examples')
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
        if manifest.get('schema') != 'countervid-freeform-subsets-v1':
            raise ValueError('Unsupported subset manifest')
        if manifest.get('preference_signal', 'textual') != args.preference_signal:
            raise ValueError('Subset manifest preference signal does not match training')
        metadata = Path(args.data_root) / 'train' / 'metadata.parquet'
        digest = hashlib.sha256(metadata.read_bytes()).hexdigest()
        if digest != manifest['metadata_sha256']['train']:
            raise ValueError('Training metadata differs from subset manifest')
        ids = manifest['subsets'][str(args.subset_size)]
        by_id = {item['id']: item for item in items}
        if len(ids) != args.subset_size or len(set(ids)) != len(ids) or any(i not in by_id for i in ids):
            raise ValueError('Invalid subset IDs')
        items = [by_id[i] for i in ids]
    validate_method_steps(args.method, args.max_steps, len(items))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.shuffle(items)
    output = Path(args.output)
    config = {key: value for key, value in vars(args).items() if key not in ('resume', 'stop_after')}
    config['ordered_ids_sha256'] = hashlib.sha256(
        json.dumps([item['id'] for item in items]).encode()).hexdigest()
    config['metadata_sha256'] = hashlib.sha256(
        (Path(args.data_root) / 'train' / 'metadata.parquet').read_bytes()).hexdigest()
    repo_root = Path(__file__).resolve().parents[1]
    config['code_sha256'] = {
        str(path.relative_to(repo_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__).resolve(),
                     repo_root / 'src/seed_video/data/countervid.py',
                     repo_root / 'src/seed_video/training/countervid_loss.py',
                     repo_root / 'src/seed_video/training/countervid_checkpoint.py',
                     repo_root / 'src/seed_video/training/countervid_seed.py')
    }
    if args.manifest:
        config['manifest_sha256'] = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    if args.method == 'seed_sequence':
        config['seed_calibration'] = {'confidence': 'base_8f_first_token_max_log_probability',
                                      'betas': [1.1, 0.8, 0.6, 0.4], 'gamma': 0.1,
                                      'teacher': 'base_16f', 'loss': 'token_reverse_kl_plus_ce'}
    checkpoint = output / 'training_checkpoint.pt'
    calibration_path = output / 'seed_calibration.pt'
    if args.resume:
        if not checkpoint.is_file() and not (args.method == 'seed_sequence' and (output / 'config.json').is_file()):
            raise FileNotFoundError(f'No checkpoint to resume: {checkpoint}')
        if json.loads((output / 'config.json').read_text()) != config:
            raise ValueError('Output configuration does not match this run')
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        local_files_only=True).to('cuda')
    model.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'], bias='none'))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    start_step = 0
    if args.resume and checkpoint.is_file():
        start_step = load_checkpoint(checkpoint, config=config, optimizer=opt,
                                     set_adapter=lambda state: set_peft_model_state_dict(model, state))
        print(f'Resumed checkpoint at step {start_step}', flush=True)

    def inputs(item, count, tokens, video_path=None):
        video_path = video_path or item['video_path']
        cap = cv2.VideoCapture(video_path)
        try:
            length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if not cap.isOpened() or length < 1:
                raise RuntimeError(f'Cannot decode {video_path}')
            frames = []
            for index in np.rint(np.linspace(0, length - 1, count)).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f'Cannot decode frame {index}: {video_path}')
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(frame, (args.size, args.size)))
        finally:
            cap.release()
        prompt = processor.apply_chat_template([{'role': 'user', 'content': [
            {'type': 'video'}, {'type': 'text', 'text': item['question']}]}],
            tokenize=False, add_generation_prompt=True)
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        batch = processor(text=[prompt], videos=[video], fps=count / max(length / fps, 0.001),
                          return_tensors='pt').to('cuda')
        prompt_len = batch['input_ids'].shape[1]
        batch['input_ids'] = torch.cat((batch['input_ids'], tokens), dim=1)
        batch['attention_mask'] = torch.cat((batch['attention_mask'], torch.ones_like(tokens)), dim=1)
        return batch, prompt_len

    seed_betas = None
    if args.method == 'seed_sequence':
        progress = {}
        if calibration_path.is_file():
            state = torch.load(calibration_path, map_location='cpu', weights_only=False)
            if state.get('config') != config:
                raise ValueError('Calibration configuration does not match this run')
            progress = state['confidences']
        item_ids = {item['id'] for item in items}
        if not set(progress).issubset(item_ids):
            raise ValueError('Calibration IDs do not match the training subset')
        if start_step and set(progress) != item_ids:
            raise ValueError('Training checkpoint requires complete matching SEED calibration')
        model.eval()
        for item in items:
            if item['id'] in progress:
                continue
            empty = torch.empty((1, 0), dtype=torch.long, device='cuda')
            inp, _ = inputs(item, 8, empty)
            with torch.no_grad(), model.disable_adapter():
                logits = model(**inp).logits[0, -1].float()
                confidence = torch.log_softmax(logits, -1).max().item()
            if not math.isfinite(confidence):
                raise FloatingPointError(f"Nonfinite confidence: {item['id']}")
            progress[item['id']] = confidence
            if len(progress) % 25 == 0:
                atomic_save(calibration_path, {'config': config, 'confidences': progress})
                print(f'SEED calibration: {len(progress)}/{len(items)}', flush=True)
        atomic_save(calibration_path, {'config': config, 'confidences': progress})
        seed_betas, cuts = confidence_betas(progress)
        print(f'SEED train-only calibration complete: {len(progress)} items; cuts={cuts}', flush=True)

    for step in range(start_step, args.max_steps):
        item = items[step % len(items)]
        ids = processor.tokenizer(item['answer'], add_special_tokens=False,
                                  return_tensors='pt')['input_ids'][:, :args.max_answer_tokens].to('cuda')
        if ids.shape[1] == 0:
            raise RuntimeError(f"Empty answer tokens: {item['id']}")
        if args.method in ('onpolicy_gkd', 'video_opd_epoch0'):
            empty = ids[:, :0]
            generation_input, prompt_len = inputs(item, 8, empty)
            model.eval()
            with torch.no_grad():
                generated = model.generate(**generation_input, max_new_tokens=args.max_answer_tokens,
                                           do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                                           use_cache=True)
            ids = generated[:, prompt_len:]
            if ids.shape[1] == 0:
                raise RuntimeError(f"Empty generated response: {item['id']}")
        input8, p8 = inputs(item, 8, ids)
        teacher = base = None
        ref_rejected = input_rejected = None
        if args.method == 'adaptive_visual_pref':
            input_rejected, p_rejected = inputs(item, 8, ids, item['rejected_video_path'])
        if args.method != 'sft':
            input16, p16 = inputs(item, 16, ids)
            model.eval()
            with torch.no_grad(), model.disable_adapter():
                teacher = model(**input16).logits[:, p16 - 1:p16 - 1 + ids.shape[1]].float()
                if args.method in ('adaptive', 'adaptive_visual_pref', 'seed_sequence'):
                    base = model(**input8).logits[:, p8 - 1:p8 - 1 + ids.shape[1]].float()
                if args.method == 'adaptive_visual_pref':
                    ref_rejected = model(**input_rejected).logits[:, p_rejected - 1:p_rejected - 1 + ids.shape[1]].float()
        model.train()
        student = model(**input8).logits[:, p8 - 1:p8 - 1 + ids.shape[1]]
        if args.method == 'seed_sequence':
            use_teacher = torch.rand((), device='cuda').item() < 0.1
            loss, info = seed_sequence_loss(student, teacher, base, ids, torch.ones_like(ids),
                                            beta=seed_betas[item['id']], use_teacher_targets=use_teacher)
            info.update(beta=torch.tensor(seed_betas[item['id']]),
                        teacher_target=torch.tensor(int(use_teacher)))
        elif args.method in ('adaptive', 'adaptive_visual_pref'):
            loss, info = adaptive_sequence_loss(student, teacher, base, ids, torch.ones_like(ids))
            if args.method == 'adaptive_visual_pref':
                student_rejected = model(**input_rejected).logits[:, p_rejected - 1:p_rejected - 1 + ids.shape[1]]
                pref, pref_info = visual_preference_loss(student, student_rejected, base, ref_rejected,
                                                         ids, torch.ones_like(ids), beta=args.preference_beta)
                loss = loss + args.preference_weight * pref
                info.update(pref_info)
        else:
            method = 'video_opd' if args.method == 'video_opd_epoch0' else args.method
            loss, info = sequence_distillation_loss(student, teacher, ids, torch.ones_like(ids),
                                                     method=method)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step + 1}: {item['id']}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0,
                                       error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        save_checkpoint(checkpoint, config=config, step=step + 1,
                        adapter={k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()},
                        optimizer=opt)
        print(json.dumps({'step': step + 1, 'id': item['id'], 'loss': loss.item(),
                          **{k: v.item() for k, v in info.items()}}), flush=True)
        if args.stop_after is not None and step + 1 >= args.stop_after:
            print(f'Stopped after checkpoint step {step + 1}; resume with --resume', flush=True)
            return
    model.save_pretrained(output / 'adapter')
    processor.save_pretrained(output / 'processor')
    print(f'Completed {args.max_steps} optimizer steps; adapter: {output / "adapter"}', flush=True)


if __name__ == '__main__':
    main()
