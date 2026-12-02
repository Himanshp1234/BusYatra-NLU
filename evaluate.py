"""Evaluate a trained BusYatra NLU checkpoint.

Reports intent accuracy, slot entity-level precision/recall/F1, and the
joint exact-match rate (correct intent AND every slot correct).
"""
import argparse
import json
import os
import random
import torch
from torch.utils.data import DataLoader

from nlu.data import (generate_dataset, build_vocab, make_collate,
                      NLUDataset, INTENTS, SLOTS, ID2INTENT, ID2SLOT,
                      PAD, CLS, UNK, load_vocab)
from nlu.model import JointNLU


def decode_bio(tags):
    """Extract (slot_type, token_span) entities from a BIO tag list."""
    ents = []
    i = 0
    while i < len(tags):
        t = tags[i]
        if t.startswith('B-'):
            slot = t[2:]
            j = i + 1
            while j < len(tags) and tags[j] == 'I-' + slot:
                j += 1
            ents.append((slot, i, j))  # slot, start, end
            i = j
        else:
            i += 1
    return ents


def evaluate(model, loader, device):
    model.eval()
    intent_correct = 0
    exact = 0
    total = 0
    # entity-level
    tp = fp = fn = 0
    preds_show = []
    with torch.no_grad():
        for ids, mask, slots, intents in loader:
            ids, mask = ids.to(device), mask.to(device)
            il, sl = model(ids, mask)
            pred_intent = il.argmax(-1).cpu().tolist()
            pred_slot = sl.argmax(-1).cpu().tolist()
            gold_slot = slots.tolist()
            gold_intent = intents.tolist()
            lengths = mask.sum(1).tolist()
            for b in range(ids.size(0)):
                L = lengths[b]
                p_int = pred_intent[b]
                g_int = gold_intent[b]
                # skip the [CLS] (index 0) for slot scoring
                p_tags = [ID2SLOT[t] for t in pred_slot[b][1:L]]
                g_tags = [ID2SLOT[t] for t in gold_slot[b][1:L]]
                p_ents = set(decode_bio(p_tags))
                g_ents = set(decode_bio(g_tags))
                tp += len(p_ents & g_ents)
                fp += len(p_ents - g_ents)
                fn += len(g_ents - p_ents)
                if p_int == g_int:
                    intent_correct += 1
                if p_int == g_int and p_tags == g_tags:
                    exact += 1
                total += 1
                if len(preds_show) < 25:
                    preds_show.append({
                        'intent_pred': ID2INTENT[p_int],
                        'intent_gold': ID2INTENT[g_int],
                        'slots_pred': p_tags,
                        'slots_gold': g_tags,
                        'ent_pred': sorted(list(p_ents)),
                        'ent_gold': sorted(list(g_ents)),
                    })
    intent_acc = intent_correct / total
    exact_acc = exact / total
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        'total': total,
        'intent_accuracy': intent_acc,
        'slot_precision': prec,
        'slot_recall': rec,
        'slot_f1': f1,
        'exact_match': exact_acc,
        'samples': preds_show,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(os.path.dirname(__file__), 'nlu_ckpt', 'busyatra_nlu.pt'))
    ap.add_argument('--vocab', default=os.path.join(os.path.dirname(__file__), 'nlu_ckpt', 'vocab.json'))
    ap.add_argument('--n', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split_seed', type=int, default=42)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'nlu_ckpt', 'evaluation_report.md'))
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    vd = load_vocab(args.vocab)
    vocab = vd['vocab']
    city_aliases = vd['city_aliases']

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ck['config']
    model = JointNLU(vocab_size=cfg['vocab_size'], n_intents=cfg['n_intents'],
                     n_slots=cfg['n_slots'], dim=cfg['dim'], n_layers=cfg['layers'],
                     n_heads=cfg['heads'], pad_id=cfg['pad_id']).to(device)
    model.load_state_dict(ck['model_state'])
    print(f'Loaded checkpoint from {args.ckpt}')

    # rebuild the SAME test split used in training
    examples = generate_dataset(n=args.n, seed=args.seed)
    rng = random.Random(args.split_seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    n = len(examples)
    nt = int(n * 0.8)
    nv = int(n * 0.1)
    test_ex = [examples[i] for i in idx[nt + nv:]]
    print(f'Test set size: {len(test_ex)}')

    collate = make_collate(vocab)
    loader = DataLoader(NLUDataset(test_ex), batch_size=32, shuffle=False, collate_fn=collate)

    res = evaluate(model, loader, device)

    # per-intent accuracy
    print('\n=== Results ===')
    print(f'Total examples : {res["total"]}')
    print(f'Intent accuracy: {res["intent_accuracy"]:.4f}')
    print(f'Slot precision : {res["slot_precision"]:.4f}')
    print(f'Slot recall    : {res["slot_recall"]:.4f}')
    print(f'Slot F1        : {res["slot_f1"]:.4f}')
    print(f'Exact match    : {res["exact_match"]:.4f}')

    # build markdown report
    hist_path = os.path.join(os.path.dirname(args.ckpt), 'history.json')
    hist = {}
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            hist = json.load(f)
    cfg_hist = hist.get('config', {})

    md = []
    md.append('# BusYatra NLU — Evaluation Report\n')
    md.append('## Model\n')
    md.append('| property | value |')
    md.append('|---|---|')
    md.append(f'| architecture | Transformer encoder (joint intent + slot) |')
    md.append(f'| hidden dim | {cfg.get("dim")} |')
    md.append(f'| layers | {cfg.get("layers")} |')
    md.append(f"| attention heads | {cfg.get('heads')} |")
    md.append(f'| parameters | {cfg_hist.get("params", "-"):,} |')
    md.append(f'| vocab size | {cfg_hist.get("vocab_size", "-")} |')
    md.append(f'| intents | {len(INTENTS)} ({", ".join(INTENTS)}) |')
    md.append(f'| slot labels | {len(SLOTS)} |')
    md.append('\n## Training\n')
    md.append('| property | value |')
    md.append('|---|---|')
    md.append(f'| dataset size | {cfg_hist.get("n", "-")} |')
    md.append(f"| train / val / test | {cfg_hist.get('train_size','-')} / {cfg_hist.get('val_size','-')} / {cfg_hist.get('test_size','-')} |")
    md.append(f'| epochs | {cfg_hist.get("epochs", "-")} |')
    md.append(f'| batch size | {cfg_hist.get("batch", "-")} |')
    md.append(f'| learning rate | {cfg_hist.get("lr", "-")} |')
    h = hist.get('history', [])
    if h:
        md.append(f'| final train loss | {h[-1]["train_loss"]:.4f} |')
        md.append(f'| best val loss | {min(x["val_loss"] for x in h):.4f} |')
    md.append('\n## Test metrics\n')
    md.append('| metric | value |')
    md.append('|---|---|')
    md.append(f'| examples | {res["total"]} |')
    md.append(f'| **intent accuracy** | **{res["intent_accuracy"]:.4f}** |')
    md.append(f'| slot precision | {res["slot_precision"]:.4f} |')
    md.append(f'| slot recall | {res["slot_recall"]:.4f} |')
    md.append(f'| slot F1 | {res["slot_f1"]:.4f} |')
    md.append(f'| **joint exact match** | **{res["exact_match"]:.4f}** |')
    md.append('\n## Sample predictions\n')
    md.append('`P` = predicted, `G` = gold (ground truth).\n')
    for s in res['samples'][:15]:
        ok = '✅' if (s['intent_pred'] == s['intent_gold'] and s['slots_pred'] == s['slots_gold']) else '⚠️'
        md.append(f'{ok} **{s["intent_pred"]}** (G: {s["intent_gold"]})  ')
        md.append(f'  - P slots: `{s["slots_pred"]}`  ')
        md.append(f'  - G slots: `{s["slots_gold"]}`  ')
        md.append('')
    md.append('\n## How to reproduce\n')
    md.append('```bash')
    md.append('cd scripts')
    md.append('python train.py --epochs 20 --n 6000')
    md.append('python evaluate.py')
    md.append('python infer.py "find bus from delhi to mumbai tomorrow for 2"')
    md.append('```\n')

    with open(args.out, 'w') as f:
        f.write('\n'.join(md))
    print(f'\nReport written to {args.out}')


if __name__ == '__main__':
    main()
