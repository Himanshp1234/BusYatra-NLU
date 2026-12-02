"""Inference for the trained BusYatra NLU model.

Loads the checkpoint + vocab, runs a query through the model, decodes the
predicted BIO tags into structured entities and resolves them (cities ->
canonical, dates -> ISO, pax -> integer), exactly the way the booking
assistant would consume them.

Usage:
    python infer.py "find bus from delhi to mumbai tomorrow for 2"
    python infer.py --interactive
"""
import argparse
import os
import re
import sys
import torch

from nlu.data import tokenize, ID2INTENT, ID2SLOT, PAD, CLS, UNK, load_vocab
from nlu.model import JointNLU

# ---- date / pax resolution (post-extraction) ----
WEEKDAYS = ['monday', 'tuesday', 'wednesday', 'thursday',
            'friday', 'saturday', 'sunday']
MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
_PAX_WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6}


def _today():
    from datetime import date
    return date.today()


def resolve_date(expr):
    """Resolve a date expression string into an ISO date (yyyy-mm-dd),
    relative to today. Returns (iso, human_readable) or (None, None)."""
    expr = expr.strip().lower()
    if not expr:
        return None, None
    t = _today()

    def shift(days):
        d = t.shift(days) if hasattr(t, 'shift') else None
        from datetime import timedelta
        d = t + timedelta(days=days)
        return d

    if expr in ('today', 'tonight'):
        d = t
    elif expr in ('tomorrow', 'tom', 'tmrw'):
        from datetime import timedelta
        d = t + timedelta(days=1)
    elif expr in ('day after', 'day after tomorrow', 'dayafter'):
        from datetime import timedelta
        d = t + timedelta(days=2)
    elif expr == 'this weekend':
        from datetime import timedelta
        # next Saturday
        d = t + timedelta(days=(5 - t.weekday()) % 7 or 7)
    else:
        # weekday name (optionally "next <day>")
        m = re.match(r'(next\s+)?(' + '|'.join(WEEKDAYS) + r')', expr)
        if m:
            target = WEEKDAYS.index(m.group(2))
            diff = target - t.weekday()
            if diff <= 0:
                diff += 7
            if m.group(1):  # "next ..."
                diff += 7
            from datetime import timedelta
            d = t + timedelta(days=diff)
        else:
            # numeric: "25 nov", "25/11", "25-11"
            m = re.match(r'(\d{1,2})[\s/\-]+([a-z]{3,9}|\d{1,2})', expr)
            d = None
            if m:
                day = int(m.group(1))
                if m.group(2).isdigit():
                    month = int(m.group(2)) - 1
                else:
                    month = MONTHS.index(m.group(2)[:3].lower())
                from datetime import date as _date
                yr = t.year
                try:
                    d = _date(yr, month + 1, day)
                except ValueError:
                    d = None
                if d and d < t:
                    d = _date(yr + 1, month + 1, day)
    if not d:
        return None, expr
    return d.isoformat(), d.strftime('%a, %d %b')


def resolve_pax(expr):
    expr = expr.strip().lower()
    if expr in _PAX_WORDS:
        return _PAX_WORDS[expr]
    m = re.search(r'\d+', expr)
    return int(m.group()) if m else None


def decode_entities(tokens, tags):
    """tokens: list[str], tags: list[str] (BIO).

    Returns dict: slot_name -> list of span strings (in order of appearance).
    Collects ALL spans of each slot type, so multi-item orders like
    "2 tea and a veg thali" yield both meal_item spans.
    """
    out = {}
    i = 0
    while i < len(tags):
        t = tags[i]
        if t.startswith('B-'):
            slot = t[2:]
            j = i + 1
            while j < len(tags) and tags[j] == 'I-' + slot:
                j += 1
            span = ' '.join(tokens[i:j])
            out.setdefault(slot, []).append(span)
            i = j
        else:
            i += 1
    return out


def resolve_meal(span, catalog):
    """Normalize an extracted meal span against the catalog (fuzzy match)."""
    s = span.strip().lower()
    # strip a trailing plural 's' that templates sometimes attach ("2 teas")
    if s.endswith('s') and s[:-1] in catalog:
        return s[:-1]
    if s in catalog:
        return s
    # find a catalog item contained in the span (handles stray tokens)
    for item in catalog:
        if item in s or s in item:
            return item
    return s  # unresolved, return raw


def resolve_addon(span, catalog):
    """Normalize an extracted add-on span against the catalog."""
    s = span.strip().lower()
    if s in catalog:
        return s
    for item in catalog:
        if item in s or s in item:
            return item
    return s


def resolve_qty(span):
    """Resolve a quantity token (digit or word) to an int."""
    expr = span.strip().lower()
    qty_words = {'a': 1, 'one': 1, 'couple': 2, 'two': 2, 'three': 3,
                 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8}
    if expr in qty_words:
        return qty_words[expr]
    m = re.search(r'\d+', expr)
    return int(m.group()) if m else 1


def pair_item_qty(tokens, tags, item_slot, qty_slot):
    """Pair each item entity with the quantity that immediately precedes it.

    Quantities attach to the next item to their right (English order:
    "two tea", "2 veg thali"), so "a chicken biryani and two tea" yields
    chicken biryani -> 1, tea -> 2. Items with no preceding qty default to 1.
    Returns list of (item_span, qty_int) in token order.
    """
    items, qtys = [], []
    i = 0
    while i < len(tags):
        t = tags[i]
        if t.startswith('B-'):
            slot = t[2:]
            j = i + 1
            while j < len(tags) and tags[j] == 'I-' + slot:
                j += 1
            span = ' '.join(tokens[i:j])
            if slot == item_slot:
                items.append((i, j, span))
            elif slot == qty_slot:
                qtys.append((i, j, span))
            i = j
        else:
            i += 1
    assigned = [None] * len(items)
    for (qs, qe, qspan) in qtys:
        # nearest item whose start is at or to the right of this qty's end.
        # `>=` (not `>`) because entity end is exclusive: a qty occupying
        # token index k has end k+1... actually end == start of the next
        # token, so an item beginning right after the qty has start == qe.
        for idx in range(len(items)):
            if items[idx][0] >= qe:
                assigned[idx] = qspan
                break
    return [(items[idx][2], resolve_qty(assigned[idx]) if assigned[idx] else 1)
            for idx in range(len(items))]


class NLUInferer:
    def __init__(self, ckpt_path, vocab_path, device=None):
        self.device = device or torch.device('cpu')
        vd = load_vocab(vocab_path)
        self.vocab = vd['vocab']
        self.city_aliases = vd['city_aliases']
        self.meal_items = vd.get('meal_items', [])
        self.addon_types = vd.get('addon_types', [])
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg = ck['config']
        self.model = JointNLU(
            vocab_size=cfg['vocab_size'], n_intents=cfg['n_intents'],
            n_slots=cfg['n_slots'], dim=cfg['dim'], n_layers=cfg['layers'],
            n_heads=cfg['heads'], pad_id=cfg['pad_id']).to(self.device)
        self.model.load_state_dict(ck['model_state'])
        self.model.eval()
        self.pad_id = self.vocab[PAD]

    def predict(self, query):
        tokens = tokenize(query)
        ids = [self.vocab[CLS]] + [self.vocab.get(t, self.vocab[UNK]) for t in tokens]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        mask = torch.ones_like(x, dtype=torch.bool)
        with torch.no_grad():
            il, sl = self.model(x, mask)
        intent = ID2INTENT[il.argmax(-1).item()]
        slot_ids = sl.argmax(-1)[0].tolist()
        tags = [ID2SLOT[s] for s in slot_ids[1:len(tokens) + 1]]  # drop [CLS]
        ents = decode_entities(tokens, tags)

        # cities / date / pax (first occurrence each)
        from_city = to_city = None
        if ents.get('from_city'):
            key = ents['from_city'][0].lower()
            from_city = self.city_aliases.get(key, ents['from_city'][0].title())
        if ents.get('to_city'):
            key = ents['to_city'][0].lower()
            to_city = self.city_aliases.get(key, ents['to_city'][0].title())
        date_iso = date_human = None
        date_raw = ents['date_expr'][0] if ents.get('date_expr') else None
        if date_raw:
            date_iso, date_human = resolve_date(date_raw)
        passengers = resolve_qty(ents['pax_num'][0]) if ents.get('pax_num') else None

        # meals (item + quantity, paired by position)
        meal_pairs = pair_item_qty(tokens, tags, 'meal_item', 'meal_qty')
        meals = [{'item': resolve_meal(s, self.meal_items), 'qty': q}
                 for s, q in meal_pairs]

        # add-ons (type + quantity, paired by position)
        addon_pairs = pair_item_qty(tokens, tags, 'addon_type', 'addon_qty')
        addons = [{'type': resolve_addon(s, self.addon_types), 'qty': q}
                  for s, q in addon_pairs]

        return {
            'query': query,
            'tokens': tokens,
            'tags': tags,
            'intent': intent,
            'from_city': from_city,
            'to_city': to_city,
            'date': date_raw,
            'date_iso': date_iso,
            'date_human': date_human,
            'passengers': passengers,
            'meals': meals,
            'addons': addons,
        }


def _default_paths():
    base = os.path.dirname(__file__)
    return (os.path.join(base, 'nlu_ckpt', 'busyatra_nlu.pt'),
            os.path.join(base, 'nlu_ckpt', 'vocab.json'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('query', nargs='?', default=None)
    ap.add_argument('--interactive', action='store_true')
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--vocab', default=None)
    args = ap.parse_args()

    ckpt = args.ckpt or _default_paths()[0]
    vocab = args.vocab or _default_paths()[1]
    if not os.path.exists(ckpt):
        print(f'Checkpoint not found: {ckpt}\nTrain the model first: python train.py')
        sys.exit(1)

    inferer = NLUInferer(ckpt, vocab)

    def run(q):
        r = inferer.predict(q)
        print(f'\nQuery   : {r["query"]}')
        print(f'Tokens  : {r["tokens"]}')
        print(f'Tags    : {r["tags"]}')
        print(f'Intent  : {r["intent"]}')
        print(f'From    : {r["from_city"]}')
        print(f'To      : {r["to_city"]}')
        print(f'Date    : {r.get("date")} -> {r.get("date_iso")} ({r.get("date_human", "")})')
        print(f'Pax     : {r["passengers"]}')
        if r['meals']:
            print(f'Meals   : ' + ', '.join(f"{m["qty"]}x {m["item"]}" for m in r['meals']))
        if r['addons']:
            print(f'Add-ons : ' + ', '.join(f"{a["qty"]}x {a["type"]}" for a in r['addons']))
        return r

    if args.interactive:
        print('BusYatra NLU interactive mode. Ctrl-D / Ctrl-C to exit.')
        while True:
            try:
                q = input('\n> ').strip()
            except (EOFError, KeyboardInterrupt):
                print('\nbye'); break
            if q:
                run(q)
    elif args.query:
        run(args.query)
    else:
        # demo suite
        demo = [
            'find bus from delhi to mumbai tomorrow for 2',
            'bus from bangalore to chennai on friday',
            'pune to mumbai tonight',
            'mumbai se pune ka bus',
            # food court
            'add 2 veg thali for my delhi to mumbai trip',
            'get me a chicken biryani and two tea for tonight',
            'preorder 3 masala dosa for tomorrow pune to goa bus',
            'i want a coffee and a samosa on the bangalore to chennai journey',
            # service add-ons
            'add wheelchair assistance for my trip',
            'i need 2 extra baggage and travel insurance',
            'upgrade to preferred seat for delhi to jaipur tomorrow',
            'please add blanket and pillow for tonight',
            # mixed / support
            'show my bookings',
            'cancel my ticket',
            'hi',
            'what can you do',
        ]
        print('=== BusYatra NLU demo ===\n')
        for q in demo:
            run(q)


if __name__ == '__main__':
    main()
