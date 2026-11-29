#!/usr/bin/env python3
"""Compare Qwen base and a CounterVid PEFT adapter on full VideoHallucer tasks."""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from seed_video.data.transfer import VH_TASKS


def read_pairs(root, tasks):
    root = Path(root)
    result = []
    for task in tasks:
        sub = VH_TASKS[task]
        folder = root / sub
        videos = {}
        for path in sorted(folder.rglob('*')):
            if path.is_file() and path.suffix.lower() in ('.mp4', '.mkv', '.webm', '.avi', '.mov'):
                if path.name in videos and path.resolve() != videos[path.name].resolve():
                    raise ValueError(f'Ambiguous video name: {path.name}')
                videos[path.name] = path
        seen = set()
        for ex in json.loads((folder / f'{sub}.json').read_text()):
            basic, hallucination = ex['basic'], ex['hallucination']
            signature = tuple(x for q in (basic, hallucination) for x in (q['video'], q['question']))
            if signature in seen:
                continue
            seen.add(signature)
            pair_id = f'{task}/{len(seen) - 1}'
            for role, q in (('basic', basic), ('hallucination', hallucination)):
                filename = Path(q['video']).name
                if filename not in videos:
                    raise FileNotFoundError(f'{task}: {filename}')
                answer = q['answer'].strip().lower()
                if answer not in ('yes', 'no'):
                    raise ValueError(f'Invalid answer in {pair_id}: {answer}')
                result.append(dict(task=task, pair_id=pair_id, role=role,
                                   video=str(videos[filename].resolve()), question=q['question'], answer=answer))
        if not seen:
            raise ValueError(f'No pairs in {folder}')
    return result


def parse_generated_answer(text):
    """Require an unambiguous leading yes/no, with optional answer label."""
    cleaned = text.strip()
    cleaned = re.sub(r'^(?:answer\s*:\s*)', '', cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.lstrip(' \t\r\n"\'`*')
    leading = re.match(r'^(yes|no)\b', cleaned, flags=re.IGNORECASE)
    choices = {x.lower() for x in re.findall(r'\b(?:yes|no)\b', cleaned, flags=re.IGNORECASE)}
    if not leading or len(choices) != 1:
        return 'invalid'
    return leading.group(1).lower()


def summarize(rows, models=('base', 'adaptive'), include_invalid=False):
    summary = {}
    for task in sorted({row['task'] for row in rows}):
        selected = [row for row in rows if row['task'] == task]
        pairs = {}
        for row in selected:
            pairs.setdefault(row['pair_id'], []).append(row)
        if any(len(pair) != 2 or {row['role'] for row in pair} != {'basic', 'hallucination'} for pair in pairs.values()):
            raise ValueError(f'Incomplete or duplicate pair for {task}')
        summary[task] = {'questions': len(selected), 'pairs': len(pairs)}
        for model in models:
            correct = sum(row[f'{model}_prediction'] == row['answer'] for row in selected)
            pair_correct = sum(all(row[f'{model}_prediction'] == row['answer'] for row in pair)
                               for pair in pairs.values())
            summary[task][model] = dict(correct=correct, accuracy=correct / len(selected),
                                        pair_correct=pair_correct, pair_accuracy=pair_correct / len(pairs))
            if include_invalid:
                summary[task][model]['invalid_answers'] = sum(
                    row[f'{model}_prediction'] == 'invalid' for row in selected)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--protocol', choices=['margin', 'generate'], default='margin')
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--output', required=True)
    parser.add_argument('--tasks', nargs='+', choices=sorted(VH_TASKS), default=['TPH', 'ORH'])
    parser.add_argument('--limit-pairs', type=int, help='Smoke only: first N pairs per task')
    args = parser.parse_args()
    if args.limit_pairs is not None and args.limit_pairs < 1:
        parser.error('--limit-pairs must be positive')
    if len(set(args.tasks)) != len(args.tasks):
        parser.error('Duplicate tasks')
    if args.frames < 2 or args.frames % 2:
        parser.error('--frames must be a positive even number')
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    import cv2
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    items = read_pairs(args.data_root, args.tasks)
    if args.limit_pairs:
        items = [row for row in items if int(row['pair_id'].split('/')[-1]) < args.limit_pairs]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).to('cuda')
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    yes = processor.tokenizer.encode('Yes', add_special_tokens=False)[0]
    no = processor.tokenizer.encode('No', add_special_tokens=False)[0]
    if yes == no:
        raise ValueError('Yes and No token IDs are identical')
    token_ids = {word: processor.tokenizer.encode(word, add_special_tokens=False)
                 for word in ('Yes', 'No', 'yes', 'no')}
    if any(not ids for ids in token_ids.values()):
        raise ValueError('Empty diagnostic tokenization')
    rows = []
    for item in items:
        cap = cv2.VideoCapture(item['video'])
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if not cap.isOpened() or n < 1:
                raise RuntimeError(f'Cannot read {item["video"]}')
            frames = []
            for i in np.rint(np.linspace(0, n - 1, args.frames)).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f'Cannot decode {item["video"]}: {i}')
                frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (448, 448)))
        finally:
            cap.release()
        prompt = processor.apply_chat_template([{'role': 'user', 'content': [
            {'type': 'video'}, {'type': 'text', 'text': item['question'].strip() + '\nAnswer with yes or no.'}]}],
            tokenize=False, add_generation_prompt=True)
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        inp = processor(text=[prompt], videos=[video], fps=args.frames / max(n / fps, 0.001), return_tensors='pt').to('cuda')
        with torch.no_grad():
            if args.adapter:
                with model.disable_adapter():
                    base = model(**inp).logits[0, -1].float()
                    base_generated = (model.generate(**inp, max_new_tokens=args.max_new_tokens,
                                      do_sample=False, num_beams=1, use_cache=True)
                                      if args.protocol == 'generate' else None)
                adaptive = model(**inp).logits[0, -1].float()
                adaptive_generated = (model.generate(**inp, max_new_tokens=args.max_new_tokens,
                                      do_sample=False, num_beams=1, use_cache=True)
                                      if args.protocol == 'generate' else None)
                predictions = (('base', base, base_generated), ('adaptive', adaptive, adaptive_generated))
            else:
                base = model(**inp).logits[0, -1].float()
                generated = (model.generate(**inp, max_new_tokens=args.max_new_tokens,
                             do_sample=False, num_beams=1, use_cache=True)
                             if args.protocol == 'generate' else None)
                predictions = (('base', base, generated),)
        row = dict(item)
        for name, logits, generated in predictions:
            margin = (logits[yes] - logits[no]).item()
            if not np.isfinite(margin):
                raise ValueError(f'Nonfinite {name} margin: {item["pair_id"]}')
            row[f'{name}_margin'] = margin
            if args.protocol == 'margin':
                row[f'{name}_prediction'] = 'yes' if margin > 0 else 'no'
            else:
                raw = processor.tokenizer.decode(generated[0, inp['input_ids'].shape[1]:],
                                                 skip_special_tokens=True)
                row[f'{name}_raw_output'] = raw
                row[f'{name}_prediction'] = parse_generated_answer(raw)
                row[f'{name}_margin_prediction'] = 'yes' if margin > 0 else 'no'
                row[f'{name}_first_token_logits'] = {word: logits[ids[0]].item()
                                                       for word, ids in token_ids.items()}
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = summarize(rows, ('base', 'adaptive') if args.adapter else ('base',),
                        include_invalid=args.protocol == 'generate')
    metadata = dict(model=args.model, adapter=args.adapter, tasks=args.tasks, frames=args.frames, size=448,
                    yes_token=yes, no_token=no, limit_pairs=args.limit_pairs,
                    protocol=('first-token Yes/No margin' if args.protocol == 'margin'
                              else 'greedy generation with strict Yes/No parser'), results=summary)
    if args.protocol == 'generate':
        metadata.update(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
                        invalid_policy='counted incorrect in question and pair accuracy',
                        diagnostic_token_ids=token_ids,
                        diagnostic_note='first token logit only; IDs may have multiple tokens')
        for task, result in summary.items():
            task_rows = [row for row in rows if row['task'] == task]
            for name in ('base', 'adaptive') if args.adapter else ('base',):
                result[name]['margin_wrong_generate_correct'] = sum(
                    row[f'{name}_margin_prediction'] != row['answer'] and
                    row[f'{name}_prediction'] == row['answer'] for row in task_rows)
                result[name]['margin_correct_generate_wrong_or_invalid'] = sum(
                    row[f'{name}_margin_prediction'] == row['answer'] and
                    row[f'{name}_prediction'] != row['answer'] for row in task_rows)
    (out / 'predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (out / 'summary.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('EVALUATION COMPLETE:', json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
