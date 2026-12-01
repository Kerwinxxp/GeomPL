"""GeoRanker scoring with a shared image prefix (KV cache), numerically equivalent to
belief_elicit.georanker_belief.score_rewards (variant B: image + GPS + label text).

The reference implementation re-encodes the image once per candidate and computes
full-vocabulary logits for every token. Here the image and the common prompt prefix
are encoded once; each candidate only runs its own suffix tokens, and the reward is
read from the last real token through the value head, exactly as RewardModel does.
validate_fast.py checks agreement against the reference on real images.

Requires runtime.activate("georanker") before import.
"""
import torch

from belief_elicit.georanker_belief import _img_str, build_message, get_model


def _prefix_and_suffixes(proc, pil_image, cand_gps, cand_texts):
    from qwen_vl_utils import process_vision_info
    img_str = _img_str(pil_image)
    msgs = [build_message(img_str, g, text=t) for g, t in zip(cand_gps, cand_texts)]
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    image_inputs, _ = process_vision_info(msgs[:1])
    full0 = proc(text=[texts[0]], images=image_inputs, return_tensors="pt")
    ids0 = full0["input_ids"][0]
    vend = proc.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    cut = int((ids0 == vend).nonzero()[-1]) + 1
    head = ids0[:cut]
    tails = [proc.tokenizer(t.split("<|vision_end|>", 1)[1], add_special_tokens=False)["input_ids"]
             for t in texts]
    if not torch.equal(torch.cat([head, torch.tensor(tails[0])]), ids0):
        raise RuntimeError("prefix/suffix tokenisation does not reproduce the processor's input_ids")
    n = min(len(t) for t in tails)
    k = 0
    while k < n - 1 and all(t[k] == tails[0][k] for t in tails):
        k += 1
    prefix = torch.cat([head, torch.tensor(tails[0][:k], dtype=head.dtype)])
    return prefix, [t[k:] for t in tails], full0


@torch.no_grad()
def score_rewards_fast(pil_image, cand_gps, cand_texts, batch_size=32):
    from transformers import DynamicCache
    model, proc = get_model()
    inner = model.base_model.model          # RewardModel (PEFT-wrapped layers inside)
    qwen = inner.model                       # Qwen2VLModel: visual + language model
    w = _head_weight(inner.value_head)
    prefix, suffixes, full0 = _prefix_and_suffixes(proc, pil_image, cand_gps, cand_texts)
    dev = "cuda"
    prefix = prefix.unsqueeze(0).to(dev)
    grid = full0["image_grid_thw"].to(dev)
    ones = torch.ones_like(prefix)
    pos, _ = qwen.get_rope_index(prefix, grid, None, attention_mask=ones)
    out = qwen(input_ids=prefix, attention_mask=ones, position_ids=pos,
               pixel_values=full0["pixel_values"].to(dev), image_grid_thw=grid, use_cache=True)
    kv = [(layer.keys, layer.values) for layer in out.past_key_values.layers]
    P = prefix.shape[1]
    start = int(pos.max()) + 1
    pad = proc.tokenizer.pad_token_id
    rewards = []
    for i in range(0, len(suffixes), batch_size):
        chunk = suffixes[i:i + batch_size]
        bs, T = len(chunk), max(len(s) for s in chunk)
        ids = torch.full((bs, T), pad, dtype=torch.long)
        mask = torch.zeros((bs, T), dtype=torch.long)
        for r, s in enumerate(chunk):              # right padding: pads come after real tokens
            ids[r, :len(s)] = torch.tensor(s)
            mask[r, :len(s)] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        cache = DynamicCache()
        for li, (k, v) in enumerate(kv):
            cache.update(k.expand(bs, -1, -1, -1).contiguous(), v.expand(bs, -1, -1, -1).contiguous(), li)
        spos = (start + torch.arange(T, device=dev)).view(1, 1, T).expand(3, bs, T)
        o = qwen(input_ids=ids, attention_mask=torch.cat([torch.ones((bs, P), dtype=torch.long, device=dev), mask], 1),
                 position_ids=spos, past_key_values=cache, cache_position=torch.arange(P, P + T, device=dev),
                 use_cache=True)
        last = mask.sum(1) - 1
        h = o.last_hidden_state[torch.arange(bs, device=dev), last]
        rewards.extend(torch.nn.functional.linear(h.float(), w).squeeze(-1).cpu().tolist())
    return rewards


def _head_weight(head):
    """The active value-head weight in float32. The reference applies the head in bf16,
    which rounds rewards to ~0.06 at their magnitude; float32 removes that rounding."""
    sub = head.modules_to_save[head.active_adapters[0]] if hasattr(head, "modules_to_save") else head
    return sub.weight.float()


def score_gallery(pil_image, gallery, batch_size=32):
    """gallery: [{label, gps}] -> list of rewards in gallery order (variant B)."""
    return score_rewards_fast(pil_image, [g["gps"] for g in gallery], [g["label"] for g in gallery],
                              batch_size=batch_size)
