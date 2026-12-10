#!/usr/bin/env python3
"""Evaluate one adapter on EventHallusion misleading using first-token margins."""
import argparse
import json
import math
import sys
import warnings
from pathlib import Path


def summarize(rows):
    result = {}
    for name in ('base', 'adapter'):
        by_label = {}
        for label in ('yes', 'no'):
            selected = [r for r in rows if r['gt_answer'] == label]
            correct = sum(r['results'][name]['prediction'] == label for r in selected)
            by_label[label] = {'n': len(selected), 'correct': correct,
                               'accuracy': correct / len(selected) if selected else None}
        correct = sum(r['results'][name]['prediction'] == r['gt_answer'] for r in rows)
        result[name] = {'n': len(rows), 'correct': correct,
                        'accuracy': correct / len(rows) if rows else None,
                        'by_ground_truth': by_label}
    return result


def load_adapter_strict(loader, base, adapter):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = loader(base, adapter, is_trainable=False)
    missing = [str(w.message) for w in caught if 'missing adapter keys' in str(w.message).lower()]
    for warning in caught:
        if 'missing adapter keys' not in str(warning.message).lower():
            warnings.warn(str(warning.message), warning.category, stacklevel=2)
    if missing:
        raise RuntimeError('Adapter weights missing; evaluation invalid: ' + missing[0][:500])
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('vtdpo-root', 'data-root', 'questions-dir', 'model', 'adapter', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    if args.output.exists():
        p.error('output must not exist')
    sys.path.insert(0, str(args.vtdpo_root / 'src'))
    from video_tldpo.evaluation.eventhallusion import load_eventhallusion
    rows, contract = load_eventhallusion(args.data_root, args.questions_dir)
    rows = [row for row in rows if row['subset'] == 'misleading']
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError('No misleading rows')
    import torch
    from peft import PeftModel
    from video_tldpo.models.unified import load, prepare, answer_ids, answer_scores
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    processor, base, tokenizer = load(args.model, 'qwen25')
    model = load_adapter_strict(PeftModel.from_pretrained, base, args.adapter).eval()
    ids = answer_ids(tokenizer, 'qwen25')
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    with (args.output / 'predictions.jsonl').open('x') as output:
        for row in rows:
            batch, indices = prepare(processor, model, row, 'qwen25')
            with torch.inference_mode():
                with model.disable_adapter():
                    _, before = answer_scores(model, batch, ids)
                _, after = answer_scores(model, batch, ids)
            results = {}
            for name, margin in (('base', before), ('adapter', after)):
                value = float(margin.item())
                if not math.isfinite(value):
                    raise ValueError('Non-finite margin')
                results[name] = {'margin': value, 'prediction': 'yes' if value > 0 else 'no' if value < 0 else None}
            record = {'sample_id': row['sample_id'], 'gt_answer': row['gt_answer'],
                      'frame_indices': indices, 'results': results}
            output.write(json.dumps(record) + '\n')
            output.flush()
            records.append(record)
            print(json.dumps(record), flush=True)
    summary = {'protocol': 'first-token Yes/No margin; ties incorrect', 'subset': 'misleading',
               'negative_accuracy_definition': 'accuracy on ground-truth no questions',
               'frames': 8, 'size': 448, 'limit': args.limit, 'adapter': str(args.adapter),
               'dataset': contract, 'results': summarize(records)}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('EVENTHALLUSION EVALUATION COMPLETE:', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
