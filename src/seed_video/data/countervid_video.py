"""CounterVid video decoding and answer-forcing inputs for Qwen2.5-VL.

Same decoding as the original train_countervid_adaptive.py: uniform cv2 frame
indices, square resize, fps = frames / duration. Imports are lazy.
"""


def decode_frames(path, count, size):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    try:
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not cap.isOpened() or length < 1:
            raise RuntimeError(f'Cannot decode {path}')
        frames = []
        for index in np.rint(np.linspace(0, length - 1, count)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'Cannot decode frame {index}: {path}')
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(frame, (size, size)))
    finally:
        cap.release()
    return frames, count / max(length / fps, 0.001)


def answer_batch(processor, question, frames, sample_fps, tokens, device='cuda'):
    """Chat prompt + video, followed by forced answer tokens [1, n]. Returns (batch, prompt_len)."""
    import numpy as np
    import torch

    prompt = processor.apply_chat_template([{'role': 'user', 'content': [
        {'type': 'video'}, {'type': 'text', 'text': question}]}],
        tokenize=False, add_generation_prompt=True)
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    batch = processor(text=[prompt], videos=[video], fps=sample_fps, return_tensors='pt').to(device)
    prompt_len = batch['input_ids'].shape[1]
    tokens = tokens.to(batch['input_ids'].device)
    batch['input_ids'] = torch.cat((batch['input_ids'], tokens), dim=1)
    batch['attention_mask'] = torch.cat((batch['attention_mask'], torch.ones_like(tokens)), dim=1)
    return batch, prompt_len


def reset_rope(model):
    for module in model.modules():
        if hasattr(module, 'rope_deltas'):
            module.rope_deltas = None


def answer_logits(model, batch, prompt_len, n):
    """Logits predicting the n forced answer tokens: [1, n, vocab]."""
    reset_rope(model)
    return model(**batch).logits[:, prompt_len - 1:prompt_len - 1 + n]


def answer_ids(tokenizer, answer, max_tokens, append_eos):
    """Answer token ids [1, n]; optionally append <|im_end|> as in the TACT notebook."""
    import torch

    ids = tokenizer(answer, add_special_tokens=False)['input_ids'][:max_tokens]
    if not ids:
        raise RuntimeError('Empty answer tokens')
    if append_eos:
        eos = tokenizer.convert_tokens_to_ids('<|im_end|>')
        if eos is None or eos == tokenizer.unk_token_id:
            raise RuntimeError('Tokenizer has no <|im_end|> token')
        ids = ids + [eos]
    return torch.tensor([ids], dtype=torch.long)
