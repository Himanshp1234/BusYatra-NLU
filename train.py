"""Train the BusYatra NLU model (joint intent + slot transformer).

Run:
    cd /home/z/my-project/scripts
    python train.py --epochs 20
"""
import argparse
import json
import os
import time
import random
import torch
from torch.utils.data import DataLoader

from nlu.data import (generate_dataset, build_vocab, make_collate,
                      save_vocab, NLUDataset, INTENTS, SLOTS, PAD)
from nlu.model import JointNLU


def split(examples, train=0.8, val=0.1, test=0.1, seed=42):
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    n = len(examples)
    nt = int(n * train)
    nv = int(n * val)
    tr = [examples[i] for i in idx[:nt]]
    va = [examples[i] for i in idx[nt:nt + nv]]
    te = [examples[i] for i in idx[nt + nv:]]
    return tr, va, te


def evaluate_loss(model, loader, device):
    model.eval()
    total, ni, ns, nb = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for ids, mask, slots, intents in loader:
            ids, mask, slots, intents = [x.to(device) for x in (ids, mask, slots, intents)]
            il, sl = model(ids, mask)
            loss, il_l, sl_l = model.loss(il, sl, intents, slots)
            total += loss.item() * ids.size(0)
            ni += il_l.item() * ids.size(0)
            ns += sl_l.item() * ids.size(0)
            nb += ids.size(0)
    return total / nb, ni / nb, ns / nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--n', type=int, default=6000, help='dataset size')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--dim', type=int, default=128)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'nlu_ckpt'))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    os.makedirs(args.out, exist_ok=True)

    # ---- data ----
    print(f'Generating {args.n} examples...')
    examples = generate_dataset(n=args.n, seed=args.seed)
    train_ex, val_ex, test_ex = split(examples, seed=args.seed)
    print(f'Split: train={len(train_ex)} val={len(val_ex)} test={len(test_ex)}')

    vocab = build_vocab(train_ex)
    print(f'Vocab size: {len(vocab)} | intents={len(INTENTS)} slots={len(SLOTS)}')
    save_vocab(vocab, os.path.join(args.out, 'vocab.json'))

    collate = make_collate(vocab)
    train_loader = DataLoader(NLUDataset(train_ex), batch_size=args.batch,
                              shuffle=True, collate_fn=collate)
    val_loader = DataLoader(NLUDataset(val_ex), batch_size=args.batch,
                            shuffle=False, collate_fn=collate)
    test_loader = DataLoader(NLUDataset(test_ex), batch_size=args.batch,
                             shuffle=False, collate_fn=collate)

    # ---- model ----
    model = JointNLU(vocab_size=len(vocab), n_intents=len(INTENTS),
                     n_slots=len(SLOTS), dim=args.dim, n_layers=args.layers,
                     n_heads=args.heads, pad_id=vocab[PAD]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model params: {n_params:,}')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = float('inf')
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        nb = 0
        for ids, mask, slots, intents in train_loader:
            ids, mask, slots, intents = [x.to(device) for x in (ids, mask, slots, intents)]
            opt.zero_grad()
            il, sl = model(ids, mask)
            loss, _, _ = model.loss(il, sl, intents, slots)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item() * ids.size(0)
            nb += ids.size(0)
        tr_loss = ep_loss / nb
        va_loss, va_il, va_sl = evaluate_loss(model, val_loader, device)
        history.append({'epoch': epoch, 'train_loss': tr_loss,
                        'val_loss': va_loss, 'val_intent': va_il, 'val_slot': va_sl})
        marker = ''
        if va_loss < best_val:
            best_val = va_loss
            torch.save({'model_state': model.state_dict(),
                        'config': {'dim': args.dim, 'layers': args.layers,
                                   'heads': args.heads, 'vocab_size': len(vocab),
                                   'n_intents': len(INTENTS), 'n_slots': len(SLOTS),
                                   'pad_id': vocab[PAD]}},
                       os.path.join(args.out, 'busyatra_nlu.pt'))
            marker = '  <- saved'
        print(f'epoch {epoch:2d}/{args.epochs}  train {tr_loss:.4f}  '
              f'val {va_loss:.4f} (i {va_il:.4f}, s {va_sl:.4f}){marker}')

    dt = time.time() - t0
    print(f'\nTraining done in {dt:.1f}s. Best val loss: {best_val:.4f}')

    with open(os.path.join(args.out, 'history.json'), 'w') as f:
        json.dump({'history': history,
                   'config': {'epochs': args.epochs, 'batch': args.batch,
                              'lr': args.lr, 'n': args.n, 'dim': args.dim,
                              'layers': args.layers, 'heads': args.heads,
                              'params': n_params,
                                  'train_size': len(train_ex),
                                  'val_size': len(val_ex),
                                  'test_size': len(test_ex),
                                  'vocab_size': len(vocab)}}, f, indent=2)

    # save a sample of the dataset for reference
    with open(os.path.join(args.out, 'dataset_sample.json'), 'w') as f:
        json.dump(examples[:50], f, indent=2)

    print(f'Checkpoint written to {args.out}/')


if __name__ == '__main__':
    main()
