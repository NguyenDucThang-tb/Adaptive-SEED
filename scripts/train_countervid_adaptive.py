#!/usr/bin/env python3
"""Experimental CounterVid LoRA distillation (token-gain adaptive, KD baselines, and TACT)."""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

TACT_METHODS = ('tact', 'tact_kd')
METHODS = ('sft', 'kd_basic', 'onpolicy_gkd', 'adaptive', 'adaptive_visual_pref') + TACT_METHODS


def summarize_stats(rows):
    """Mean/min/max of numeric diagnostic fields (used by --diagnose)."""
    keys = sorted({k for row in rows for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    summary = {}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row]
        summary[key] = dict(mean=sum(values) / len(values), min=min(values), max=max(values))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-steps', type=int, default=2, help='Optimizer steps')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-answer-tokens', type=int, default=128)
    parser.add_argument('--size', type=int, default=448)
    parser.add_argument('--method', choices=METHODS, default='adaptive')
    parser.add_argument('--preference-signal', choices=['textual', 'visual'], default='textual')
    parser.add_argument('--preference-beta', type=float, default=0.1)
    parser.add_argument('--preference-weight', type=float, default=0.1)
    parser.add_argument('--grad-accum', type=int, default=1, help='Samples per optimizer step')
    parser.add_argument('--lr-schedule', choices=['constant', 'cosine'], default='constant',
                        help='cosine = 5%% warmup + cosine decay over --max-steps (TACT notebook)')
    parser.add_argument('--frames', type=int, default=8, help='Frames for student and all TACT branches')
    parser.add_argument('--lambda-ce', type=float, default=0.1, help='TACT/TACT-KD CE weight')
    parser.add_argument('--select-frac', type=float, default=0.25)
    parser.add_argument('--plaus-alpha', type=float, default=0.1)
    parser.add_argument('--pos-token-frac', type=float, default=0.25)
    parser.add_argument('--pos-alpha', type=float, default=0.8, help='TACT foreground weight')
    parser.add_argument('--pos-alpha-s', type=float, default=0.8, help='TACT persistence weight')
    parser.add_argument('--pos-beta', type=float, default=0.4, help='TACT temporal weight')
    parser.add_argument('--positive-backend', choices=['tact', 'benchmark_forse'], default='tact')
    parser.add_argument('--forse-implementation', help='Path to benchmark positive_feature/enhancement.py')
    parser.add_argument('--birefnet', default='ZhengPeng7/BiRefNet', help='BiRefNet id or local snapshot (tact)')
    parser.add_argument('--fg-cache-dir', help='Foreground grid cache; default <output>/fg_cache')
    parser.add_argument('--diagnose', type=int, metavar='N',
                        help='TACT only: compute teacher targets for N items, write diagnostics, do not train')
    parser.add_argument('--manifest', help='Frozen subset manifest from prepare_countervid_subsets.py')
    parser.add_argument('--subset-size', type=int, help='Subset size within the manifest')
    parser.add_argument('--resume', action='store_true', help='Resume the checkpoint in --output')
    parser.add_argument('--stop-after', type=int, help='Stop after this many steps for resume testing')
    args = parser.parse_args()
    if args.max_steps < 1 or args.max_answer_tokens < 1 or args.size < 1 or args.grad_accum < 1:
        parser.error('step, token, size and grad-accum limits must be positive')
    if args.frames < 2 or args.frames % 2:
        parser.error('--frames must be a positive even number')
    if bool(args.manifest) != (args.subset_size is not None):
        parser.error('--manifest and --subset-size must be supplied together')
    if args.stop_after is not None and not 1 <= args.stop_after < args.max_steps:
        parser.error('--stop-after must be between 1 and max-steps minus 1')
    needs_rejected = args.method in ('adaptive_visual_pref',) + TACT_METHODS
    if needs_rejected and args.preference_signal != 'visual':
        parser.error(f'{args.method} requires --preference-signal visual (counterfactual V-)')
    if not math.isfinite(args.preference_beta) or args.preference_beta <= 0:
        parser.error('--preference-beta must be finite and positive')
    if not math.isfinite(args.preference_weight) or args.preference_weight < 0:
        parser.error('--preference-weight must be finite and nonnegative')
    if any(not math.isfinite(x) or x < 0 for x in (args.pos_alpha, args.pos_alpha_s, args.pos_beta)):
        parser.error('TACT positive weights must be finite and nonnegative')
    if args.positive_backend == 'benchmark_forse' and (args.method != 'tact' or not args.forse_implementation):
        parser.error('benchmark_forse requires --method tact and --forse-implementation')
    if args.positive_backend == 'tact' and args.forse_implementation:
        parser.error('--forse-implementation requires --positive-backend benchmark_forse')
    if args.diagnose is not None and (args.method != 'tact' or args.diagnose < 1 or args.resume):
        parser.error('--diagnose N requires --method tact, N >= 1 and no --resume')

    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from seed_video.data.countervid import load_freeform
    from seed_video.data.countervid_video import answer_batch, answer_ids, answer_logits, decode_frames, reset_rope
    from seed_video.training.countervid_loss import adaptive_sequence_loss, sequence_distillation_loss, visual_preference_loss
    from seed_video.training.countervid_checkpoint import save_checkpoint, load_checkpoint
    from seed_video.training.tact import TactConfig, answer_groups, cosine_warmup_factor, tact_loss, tact_target

    tact_config = TactConfig(lambda_ce=args.lambda_ce, select_frac=args.select_frac,
                             plaus_alpha=args.plaus_alpha, pos_token_frac=args.pos_token_frac,
                             pos_alpha=args.pos_alpha, pos_alpha_s=args.pos_alpha_s, pos_beta=args.pos_beta)
    if not torch.cuda.is_available():
        raise RuntimeError('This training entry point requires a CUDA GPU')
    items = load_freeform(args.data_root, 'train', args.preference_signal, require_rejected=needs_rejected)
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
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.shuffle(items)
    output = Path(args.output)
    config = {key: value for key, value in vars(args).items() if key not in ('resume', 'stop_after')}
    if args.method in TACT_METHODS:
        config['tact'] = tact_config.to_dict()
    if args.positive_backend == 'benchmark_forse':
        config['forse_implementation_sha256'] = hashlib.sha256(Path(args.forse_implementation).read_bytes()).hexdigest()
    config['ordered_ids_sha256'] = hashlib.sha256(
        json.dumps([item['id'] for item in items]).encode()).hexdigest()
    config['metadata_sha256'] = hashlib.sha256(
        (Path(args.data_root) / 'train' / 'metadata.parquet').read_bytes()).hexdigest()
    repo_root = Path(__file__).resolve().parents[1]
    config['code_sha256'] = {
        str(path.relative_to(repo_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__).resolve(),
                     repo_root / 'src/seed_video/data/countervid.py',
                     repo_root / 'src/seed_video/data/countervid_video.py',
                     repo_root / 'src/seed_video/models/tact_views.py',
                     repo_root / 'src/seed_video/training/countervid_loss.py',
                     repo_root / 'src/seed_video/training/countervid_checkpoint.py',
                     repo_root / 'src/seed_video/training/tact.py')
    }
    if args.manifest:
        config['manifest_sha256'] = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    checkpoint = output / 'training_checkpoint.pt'
    if args.resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f'No checkpoint to resume: {checkpoint}')
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    tokenizer = processor.tokenizer
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        local_files_only=True).to('cuda')
    model.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'], bias='none'))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    scheduler = None
    if args.lr_schedule == 'cosine':
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: cosine_warmup_factor(step, args.max_steps))
    start_step = 0
    if args.resume:
        start_step = load_checkpoint(checkpoint, config=config, optimizer=opt, scheduler=scheduler,
                                     set_adapter=lambda state: set_peft_model_state_dict(model, state))
        print(f'Resumed checkpoint at step {start_step}', flush=True)

    enhancer = foreground = None
    if args.method == 'tact':
        from seed_video.models.tact_views import Foreground, VisualEnhancer
        if args.positive_backend == 'benchmark_forse':
            from seed_video.models.tact_views import load_benchmark_forse, BenchmarkFoRSEEnhancer, BenchmarkFoRSEForeground
            module = load_benchmark_forse(args.forse_implementation)
            pf_config = module.PositiveFeatureConfig(alpha=args.pos_alpha, alpha_s=args.pos_alpha_s,
                                                     beta=args.pos_beta, birefnet_checkpoint=args.birefnet)
            enhancer = BenchmarkFoRSEEnhancer(model, module, pf_config)
            foreground = BenchmarkFoRSEForeground(module, args.birefnet, pf_config)
        else:
            enhancer = VisualEnhancer(model, tact_config)
            foreground = Foreground(args.birefnet, tact_config,
                                    args.fg_cache_dir or str(output / 'fg_cache'))

    def inputs(item, count, tokens, video_path=None):
        frames, sample_fps = decode_frames(video_path or item['video_path'], count, args.size)
        batch, prompt_len = answer_batch(processor, item['question'], frames, sample_fps, tokens)
        return batch, prompt_len, frames

    def tact_teacher(item, ids):
        """Frozen-base TACT target [n, V] for one item, plus the student input batch."""
        n = ids.shape[1]
        pos, p_pos, frames = inputs(item, args.frames, ids)
        info = {}
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            zo = answer_logits(model, pos, p_pos, n)[0].float()
            if args.method == 'tact_kd':
                return zo, pos, p_pos, info
            neg, p_neg, _ = inputs(item, args.frames, ids, item['rejected_video_path'])
            grid = pos['video_grid_thw'][0].tolist()
            fg = foreground(item['video_path'], frames, grid, enhancer.merge)
            enhancer.stats = {}
            with enhancer.enabled(grid, fg):
                zp = answer_logits(model, pos, p_pos, n)[0].float()
            if args.positive_backend == 'benchmark_forse' and not enhancer.stats.get('hook_applied'):
                raise RuntimeError('FoRSE teacher hook was not applied')
            zn = answer_logits(model, neg, p_neg, n)[0].float()
        reset_rope(model)
        labels = ids[0].to(zo.device)
        groups, short = answer_groups(tokenizer, ids[0, :-1].tolist())  # exclude <|im_end|>
        target, info = tact_target(zo, zp, zn, groups, tact_config, labels=labels)
        nll_pos = torch.nn.functional.cross_entropy(zo, labels).item()
        nll_neg = torch.nn.functional.cross_entropy(zn, labels).item()
        info.update(short=int(short), answer_tokens=n, base_nll_pos=nll_pos, base_nll_neg=nll_neg,
                    base_margin=nll_neg - nll_pos, **{f'pos_{k}': v for k, v in enhancer.stats.items()})
        return target, pos, p_pos, info

    if args.diagnose is not None:
        rows = []
        for item in items[:args.diagnose]:
            ids = answer_ids(tokenizer, item['answer'], args.max_answer_tokens, append_eos=True).to('cuda')
            _, _, _, info = tact_teacher(item, ids)
            rows.append(dict(id=item['id'], **info))
            print(json.dumps(rows[-1]), flush=True)
        (output / 'teacher_stats.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        summary = summarize_stats(rows)
        (output / 'teacher_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print('TACT DIAGNOSIS COMPLETE:', json.dumps({k: round(v['mean'], 4) for k, v in summary.items()}), flush=True)
        return

    def compute_loss(item):
        if args.method in TACT_METHODS:
            ids = answer_ids(tokenizer, item['answer'], args.max_answer_tokens, append_eos=True).to('cuda')
            target, batch, prompt_len, info = tact_teacher(item, ids)
            model.train()
            student = answer_logits(model, batch, prompt_len, ids.shape[1])[0]
            loss, parts = tact_loss(student, target, ids[0], args.lambda_ce)
            info.update(parts)
            return loss, info
        ids = answer_ids(tokenizer, item['answer'], args.max_answer_tokens, append_eos=False).to('cuda')
        if args.method == 'onpolicy_gkd':
            empty = ids[:, :0]
            generation_input, prompt_len, _ = inputs(item, 8, empty)
            model.eval()
            reset_rope(model)
            with torch.no_grad():
                generated = model.generate(**generation_input, max_new_tokens=args.max_answer_tokens,
                                           do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                                           use_cache=True)
            ids = generated[:, prompt_len:]
            if ids.shape[1] == 0:
                raise RuntimeError(f"Empty generated response: {item['id']}")
        n = ids.shape[1]
        input8, p8, _ = inputs(item, 8, ids)
        teacher = base = None
        ref_rejected = input_rejected = None
        if args.method == 'adaptive_visual_pref':
            input_rejected, p_rejected, _ = inputs(item, 8, ids, item['rejected_video_path'])
        if args.method != 'sft':
            input16, p16, _ = inputs(item, 16, ids)
            model.eval()
            with torch.no_grad(), model.disable_adapter():
                teacher = answer_logits(model, input16, p16, n).float()
                if args.method in ('adaptive', 'adaptive_visual_pref'):
                    base = answer_logits(model, input8, p8, n).float()
                if args.method == 'adaptive_visual_pref':
                    ref_rejected = answer_logits(model, input_rejected, p_rejected, n).float()
        model.train()
        student = answer_logits(model, input8, p8, n)
        if args.method in ('adaptive', 'adaptive_visual_pref'):
            loss, info = adaptive_sequence_loss(student, teacher, base, ids, torch.ones_like(ids))
            if args.method == 'adaptive_visual_pref':
                student_rejected = answer_logits(model, input_rejected, p_rejected, n)
                pref, pref_info = visual_preference_loss(student, student_rejected, base, ref_rejected,
                                                         ids, torch.ones_like(ids), beta=args.preference_beta)
                loss = loss + args.preference_weight * pref
                info.update(pref_info)
        else:
            loss, info = sequence_distillation_loss(student, teacher, ids, torch.ones_like(ids),
                                                     method=args.method)
        return loss, info

    for step in range(start_step, args.max_steps):
        records = []
        for micro in range(args.grad_accum):
            item = items[(step * args.grad_accum + micro) % len(items)]
            loss, info = compute_loss(item)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step + 1}: {item['id']}")
            (loss / args.grad_accum).backward()
            records.append({'id': item['id'], 'loss': loss.item(),
                            **{k: float(v.item() if torch.is_tensor(v) else v) for k, v in info.items()}})
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        if scheduler is not None:
            scheduler.step()
        opt.zero_grad(set_to_none=True)
        save_checkpoint(checkpoint, config=config, step=step + 1,
                        adapter={k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()},
                        optimizer=opt, scheduler=scheduler)
        if args.grad_accum == 1:
            print(json.dumps({'step': step + 1, **records[0]}), flush=True)
        else:
            keys = [k for k in records[0] if k != 'id']
            mean = {k: sum(r[k] for r in records) / len(records) for k in keys}
            print(json.dumps({'step': step + 1, 'lr': opt.param_groups[0]['lr'],
                              'ids': [r['id'] for r in records], **mean}), flush=True)
        if args.stop_after is not None and step + 1 >= args.stop_after:
            print(f'Stopped after checkpoint step {step + 1}; resume with --resume', flush=True)
            return
    model.save_pretrained(output / 'adapter')
    processor.save_pretrained(output / 'processor')
    print(f'Completed {args.max_steps} optimizer steps; adapter: {output / "adapter"}', flush=True)


if __name__ == '__main__':
    main()
