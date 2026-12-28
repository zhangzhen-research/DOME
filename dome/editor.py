"""Edit requests and stage (c): MEMIT-style closed-form updates of the FFN output
projections (wo) of the critical layers."""
import time

import torch
import torch.distributed as dist

from dome.nethook import encode_batch, get_module
from dome.utils import docid_to_str


@torch.no_grad()
def build_requests(model, tokenizer, items, docid_map, max_len=32, batch_size=64):
    """items: list of (text, doc_idx). Every docid position the model gets wrong under
    teacher forcing becomes a request {text, prefix (gold tokens before it), target}."""
    device = next(model.parameters()).device
    requests, n_correct = [], 0
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        enc = tokenizer([str(t) for t, _ in batch], return_tensors='pt', padding=True,
                        truncation=True, max_length=max_len).to(device)
        gold = [tokenizer.encode(docid_to_str(docid_map[int(d)]), add_special_tokens=False) for _, d in batch]
        labels = torch.full((len(batch), max(len(g) for g in gold)), -100, dtype=torch.long)
        for j, g in enumerate(gold):
            labels[j, :len(g)] = torch.tensor(g)
        pred = model(**enc, labels=labels.to(device)).logits.argmax(-1).cpu()
        for j, (text, _) in enumerate(batch):
            wrong = [k for k, tok in enumerate(gold[j]) if pred[j, k] != tok]
            n_correct += int(not wrong)
            for k in wrong:
                requests.append({'text': str(text), 'prefix': gold[j][:k], 'target': gold[j][k]})
    return requests, n_correct


def _decoder_batches(model, tokenizer, requests, max_len, batch_size, cache):
    # Only decoder weights change. Bound the per-rank cache for large edits.
    device = next(model.parameters()).device
    budget = 1 << 30
    for i in range(0, len(requests), batch_size):
        if i in cache:
            batch = cache[i]
        else:
            reqs = requests[i:i + batch_size]
            enc, dec, last = encode_batch(tokenizer, [r['text'] for r in reqs], [r['prefix'] for r in reqs],
                                          max_len, device, model.config.decoder_start_token_id)
            batch = (model.get_encoder()(**enc).last_hidden_state, enc['attention_mask'], dec, last)
        budget -= sum(x.numel() * x.element_size() for x in batch)
        if budget >= 0:
            cache[i] = batch
        yield i, batch


def _layer_stats(model, batches, zs, wo, out_module, scale):
    """Sum sufficient statistics over local batches, including empty shards."""
    device = wo.weight.device
    d_model, d_ff = wo.weight.shape
    KKt = torch.zeros(d_ff, d_ff, device=device, dtype=torch.float64)
    RKt = torch.zeros(d_model, d_ff, device=device, dtype=torch.float64)
    stats = torch.zeros(2, device=device, dtype=torch.float64)
    for i, (hidden, mask, dec, last) in batches:
        rows = torch.arange(len(last), device=device)
        buf = {}
        h1 = wo.register_forward_hook(
            lambda m, inp, out: buf.__setitem__('k', inp[0][rows, last].double()))
        h2 = out_module.register_forward_hook(
            lambda m, inp, out: buf.__setitem__('h', out[rows, last].double()))
        try:
            model.get_decoder()(input_ids=dec, encoder_hidden_states=hidden,
                                encoder_attention_mask=mask, use_cache=False)
        finally:
            h1.remove()
            h2.remove()
        k = buf['k']
        r = (zs[i:i + len(last)].double() - buf['h']) * scale
        KKt.addmm_(k.T, k)
        RKt.addmm_(r.T, k)
        stats[0] += r.norm(dim=-1).sum()
        stats[1] += len(last)
    if dist.is_initialized():
        for tensor in (KKt, RKt, stats):
            dist.reduce(tensor, dst=0)
    return KKt, RKt, stats


@torch.no_grad()
def apply_dome(model, tokenizer, requests, zs, cov, hparams, max_len=32, verbose=True):
    """Each rank supplies matching requests and zs. Only rank 0 needs cov."""
    device = next(model.parameters()).device
    main = not dist.is_initialized() or dist.get_rank() == 0
    out_module = get_module(model, hparams.module_tmp.format(hparams.layers[-1]))
    cache = {}
    zs = zs.to(device)
    for i, layer in enumerate(hparams.layers):
        start = time.perf_counter()
        wo_name = hparams.module_tmp.format(layer) + '.wo'
        wo = get_module(model, wo_name)
        batches = _decoder_batches(model, tokenizer, requests, max_len, hparams.key_batch_size, cache)
        scale = hparams.update_scale / (len(hparams.layers) - i)
        KKt, RKt, stats = _layer_stats(model, batches, zs, wo, out_module, scale)
        if main:
            KKt.add_(cov[wo_name].to(device).double(), alpha=hparams.mom2_update_weight)
            KKt.diagonal().add_(hparams.ridge)
            upd = torch.linalg.solve(KKt, RKt.T).T
            wo.weight.add_(upd.to(wo.weight.dtype))
        if dist.is_initialized():
            dist.broadcast(wo.weight, src=0)
        if main and verbose:
            rnorm = (stats[0] / stats[1]).item()
            print(f'layer {layer}: |resid| {rnorm:.3f} |upd| {upd.norm().item():.3f} '
                  f'|W| {wo.weight.norm().item():.3f} time {time.perf_counter() - start:.2f}s', flush=True)
        del KKt, RKt
    return model


@torch.no_grad()
def request_accuracy(model, tokenizer, requests, max_len=32, batch_size=64):
    """Fraction of requests whose target token is the argmax at the edited position."""
    device = next(model.parameters()).device
    counts = torch.tensor([0, len(requests)], device=device)
    for i in range(0, len(requests), batch_size):
        reqs = requests[i:i + batch_size]
        enc, dec, last = encode_batch(tokenizer, [r['text'] for r in reqs], [r['prefix'] for r in reqs],
                                      max_len, device, model.config.decoder_start_token_id)
        logits = model(**enc, decoder_input_ids=dec).logits
        pred = logits[torch.arange(len(reqs), device=device), last].argmax(-1)
        counts[0] += pred.eq(torch.tensor([r['target'] for r in reqs], device=device)).sum()
    if dist.is_initialized():
        dist.all_reduce(counts)
    hits, total = counts.tolist()
    return hits / max(1, total)
