"""Data module for BusYatra NLU.

Contains:
  - Domain constants: cities, aliases, intents, BIO slot labels
  - Word-level tokenizer
  - Templated synthetic dataset generator (search/greet/help/bookings/cancel)
  - Vocabulary builder
  - PyTorch Dataset + collate function
"""
import re
import json
import random
from collections import Counter

# ----------------------------------------------------------------------
# Domain constants
# ----------------------------------------------------------------------
CITIES = [
    "Delhi", "Mumbai", "Bangalore", "Pune", "Jaipur", "Agra", "Chandigarh",
    "Lucknow", "Ahmedabad", "Goa", "Chennai", "Hyderabad", "Kolkata",
    "Indore", "Bhopal", "Surat", "Nagpur", "Coimbatore", "Kochi", "Vizag"
]

# Lower-case surface form -> canonical city. Used both to generate training
# aliases and to resolve extracted spans at inference time.
CITY_ALIASES = {
    'delhi': 'Delhi', 'new delhi': 'Delhi', 'mumbai': 'Mumbai', 'bombay': 'Mumbai',
    'bangalore': 'Bangalore', 'bengaluru': 'Bangalore', 'pune': 'Pune',
    'jaipur': 'Jaipur', 'agra': 'Agra', 'chandigarh': 'Chandigarh',
    'lucknow': 'Lucknow', 'ahmedabad': 'Ahmedabad', 'goa': 'Goa',
    'chennai': 'Chennai', 'madras': 'Chennai', 'hyderabad': 'Hyderabad',
    'kolkata': 'Kolkata', 'calcutta': 'Kolkata', 'indore': 'Indore',
    'bhopal': 'Bhopal', 'surat': 'Surat', 'nagpur': 'Nagpur',
    'coimbatore': 'Coimbatore', 'kochi': 'Kochi', 'cochin': 'Kochi',
    'vizag': 'Vizag', 'visakhapatnam': 'Vizag'
}

# Surface forms (lowercase) the model may see for cities
CITY_SURFACES = list(CITY_ALIASES.keys())

INTENTS = ['search', 'greet', 'help', 'bookings', 'cancel',
           'order_food', 'request_service']
INTENT2ID = {name: idx for idx, name in enumerate(INTENTS)}
ID2INTENT = {idx: name for idx, name in enumerate(INTENTS)}

SLOTS = [
    'O',
    'B-from_city', 'I-from_city',
    'B-to_city', 'I-to_city',
    'B-date_expr', 'I-date_expr',
    'B-pax_num', 'I-pax_num',
    'B-meal_item', 'I-meal_item',
    'B-meal_qty', 'I-meal_qty',
    'B-addon_type', 'I-addon_type',
    'B-addon_qty', 'I-addon_qty',
]
SLOT2ID = {name: idx for idx, name in enumerate(SLOTS)}
ID2SLOT = {idx: name for idx, name in enumerate(SLOTS)}

# Special tokens
PAD, CLS, UNK = '[PAD]', '[CLS]', '[UNK]'

# ----------------------------------------------------------------------
# Tokenizer (word-level, lower-cases input)
# ----------------------------------------------------------------------
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text):
    """Split into word / punctuation tokens, lower-cased."""
    return _TOKEN_RE.findall(text.lower())


# ----------------------------------------------------------------------
# Date & passenger entity generators
# ----------------------------------------------------------------------
WEEKDAYS = ['monday', 'tuesday', 'wednesday', 'thursday',
            'friday', 'saturday', 'sunday']
MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

_DATE_REL = ['today', 'tonight', 'tomorrow', 'tom', 'tmrw',
             'day after', 'day after tomorrow', 'this weekend']


def rand_date_entity():
    """Return a random date phrase (str) or None (no date mentioned)."""
    r = random.random()
    if r < 0.15:
        return None
    if r < 0.30:
        return random.choice(['today', 'tonight'])
    if r < 0.55:
        return random.choice(['tomorrow', 'tom', 'tmrw'])
    if r < 0.70:
        return random.choice(['day after', 'day after tomorrow'])
    if r < 0.86:
        return random.choice(WEEKDAYS + [f'next {d}' for d in WEEKDAYS])
    # numeric date: "25 nov", "25/11", "25-11"
    mi = random.randint(0, 11)
    d = random.randint(1, 28)
    return random.choice([f'{d} {MONTHS[mi]}', f'{d}/{mi+1}', f'{d}-{mi+1}'])


_PAX_WORDS = {'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6}


def rand_pax_num():
    """Return a random passenger-count token (str) or None."""
    r = random.random()
    if r < 0.40:
        return None
    n = random.randint(2, 6)
    if r < 0.72:
        return str(n)
    return random.choice(list(_PAX_WORDS.keys()))


# ----------------------------------------------------------------------
# Segment -> example (tokens + BIO tags + intent)
# ----------------------------------------------------------------------
def segments_to_example(segments, intent):
    """segments: list of (text, slot_or_None). Produces tokens + BIO tags."""
    tokens, tags = [], []
    for text, slot in segments:
        ws = tokenize(text)
        if not ws:
            continue
        if slot is None:
            tags.extend(['O'] * len(ws))
        else:
            tags.append('B-' + slot)
            tags.extend(['I-' + slot] * (len(ws) - 1))
        tokens.extend(ws)
    assert len(tokens) == len(tags), (tokens, tags)
    return {'tokens': tokens, 'tags': tags, 'intent': intent, 'text': ' '.join(tokens)}


def _rand_city_surface():
    return random.choice(CITY_SURFACES)


def _rand_city_pair():
    a, b = random.sample(CITY_SURFACES, 2)
    # make sure they don't resolve to the same canonical city
    while CITY_ALIASES[a] == CITY_ALIASES[b]:
        b = random.choice(CITY_SURFACES)
    return a, b


# ----------------------------------------------------------------------
# Search-template generators
# ----------------------------------------------------------------------
def _search_variants(F, T):
    """Return a list of segment-list variants for the route core."""
    return [
        [('find bus from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('find me a bus from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('search bus from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('bus from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('buses from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('need a bus from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('looking for buses from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('any bus from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('i want to go from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('show buses from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('show me buses from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('is there a bus from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('get me a bus from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('from ', None), (F, 'from_city'), (' to ', None), (T, 'to_city')],
        [(F, 'from_city'), (' to ', None), (T, 'to_city')],
        [('between ', None), (F, 'from_city'), (' and ', None), (T, 'to_city')],
        [(F, 'from_city'), ('-', None), (T, 'to_city')],
        # Hinglish code-mixed
        [(F, 'from_city'), (' se ', None), (T, 'to_city'), (' tak bus', None)],
        [(F, 'from_city'), (' se ', None), (T, 'to_city'), (' ka bus', None)],
        [('bus chahiye ', None), (F, 'from_city'), (' se ', None), (T, 'to_city')],
    ]


def _date_seg(date_ent):
    if not date_ent:
        return []
    return random.choice([
        [(' ', None), (date_ent, 'date_expr')],
        [(' on ', None), (date_ent, 'date_expr')],
        [(' for ', None), (date_ent, 'date_expr')],
        [(' by ', None), (date_ent, 'date_expr')],
    ])


def _pax_seg(pax_num):
    if not pax_num:
        return []
    return random.choice([
        [(' for ', None), (pax_num, 'pax_num')],
        [(' ', None), (pax_num, 'pax_num'), (' seats', None)],
        [(' ', None), (pax_num, 'pax_num'), (' passengers', None)],
        [(' for ', None), (pax_num, 'pax_num'), (' passengers', None)],
        [(' ', None), (pax_num, 'pax_num'), (' pax', None)],
        [(' ', None), (pax_num, 'pax_num'), (' people', None)],
        [(' ', None), (pax_num, 'pax_num'), (' travellers', None)],
    ])


def gen_search():
    F, T = _rand_city_pair()
    date_ent = rand_date_entity()
    pax_num = rand_pax_num()
    segs = random.choice(_search_variants(F, T))[:]
    # order: route, then date, then pax (occasionally pax before date)
    if random.random() < 0.15 and pax_num and date_ent:
        segs += _pax_seg(pax_num) + _date_seg(date_ent)
    else:
        segs += _date_seg(date_ent) + _pax_seg(pax_num)
    # occasionally start with a greeting-like prefix
    if random.random() < 0.10:
        segs = [(random.choice(['hi ', 'hello ', 'hey ', '']), None)] + segs
    return segments_to_example(segs, 'search')


# ----------------------------------------------------------------------
# Food-court & service add-on catalogs
# ----------------------------------------------------------------------
# Curated meal/snack items the assistant can take orders for. Multi-word
# items are space-separated (no hyphens) so the BIO decoder reassembles them.
MEAL_ITEMS = [
    'veg thali', 'chicken thali', 'biryani', 'veg biryani', 'chicken biryani',
    'sandwich', 'veg sandwich', 'masala dosa', 'idli', 'paratha', 'samosa',
    'tea', 'coffee', 'cold drink', 'water bottle', 'chips', 'biscuit',
    'upma', 'poha', 'vada', 'rajma chawal', 'chole bhature', 'pav bhaji',
    'pizza', 'burger', 'noodles', 'juice', 'lassi', 'buttermilk',
    'fruit', 'ice cream', 'gulab jamun',
]

# Service add-ons the assistant can attach to a booking. The first group
# naturally takes a quantity (e.g. "2 extra baggage"); the rest are unary.
ADDON_QTY_TYPES = ['extra baggage', 'travel insurance', 'blanket', 'pillow']
ADDON_UNARY_TYPES = [
    'wheelchair assistance', 'preferred seat', 'window seat', 'aisle seat',
    'front row seat', 'seat upgrade', 'priority boarding', 'charging port',
    'lounge access', 'pet carrier', 'medical kit',
]
ADDON_TYPES = ADDON_QTY_TYPES + ADDON_UNARY_TYPES

_QTY_WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
              'a': 1, 'couple': 2}


def rand_qty(sometimes_none=0.35):
    """Return a random quantity token (str) or None."""
    r = random.random()
    if r < sometimes_none:
        return None
    n = random.randint(1, 5)
    if r < 0.7:
        return str(n)
    return random.choice(list(_QTY_WORDS.keys()))


# ----------------------------------------------------------------------
# Food-ordering templates (intent: order_food)
# ----------------------------------------------------------------------
def _route_context_seg(prob=0.4):
    """Optionally attach 'for my <F> to <T> trip' / 'for the bus' context."""
    if random.random() > prob:
        return []
    F, T = _rand_city_pair()
    return random.choice([
        [(' for my ', None), (F, 'from_city'), (' to ', None), (T, 'to_city'), (' trip', None)],
        [(' for the ', None), (F, 'from_city'), (' to ', None), (T, 'to_city'), (' bus', None)],
        [(' on the ', None), (F, 'from_city'), (' to ', None), (T, 'to_city'), (' journey', None)],
    ])


def _food_lead():
    return random.choice([
        [('add ', None)], [('order ', None)], [('get me ', None)],
        [('i want ', None)], [('can i get ', None)], [('book ', None)],
        [('preorder ', None)], [('need ', None)], [('include ', None)],
        [("i'd like ", None)], [('please add ', None)], [('get some ', None)],
        [('bring me ', None)], [('', None)],
    ])


def _food_item_seg(meal, qty):
    """Build the meal + quantity segment(s)."""
    segs = []
    if qty:
        segs += random.choice([
            [(qty, 'meal_qty'), (' ', None), (meal, 'meal_item')],
            [(qty, 'meal_qty'), (' ', None), (meal, 'meal_item'), ('s', None)],  # "2 teas"
            [(' ', None), (qty, 'meal_qty'), (' ', None), (meal, 'meal_item')],
        ])
    else:
        segs += random.choice([
            [('a ', None), (meal, 'meal_item')],
            [('some ', None), (meal, 'meal_item')],
            [(meal, 'meal_item')],
        ])
    return segs


def gen_order_food():
    # usually one item, occasionally two ("a veg thali and a tea")
    n_items = 1 if random.random() < 0.75 else 2
    items = random.sample(MEAL_ITEMS, n_items)
    segs = _food_lead()[:]
    for i, meal in enumerate(items):
        qty = rand_qty(sometimes_none=0.45 if n_items == 1 else 0.2)
        segs += _food_item_seg(meal, qty)
        if i < n_items - 1:
            segs += [(random.choice([' and ', ', ', ' plus ']), None)]
    # trailing context: trip route and/or date
    if random.random() < 0.45:
        segs += _route_context_seg(prob=1.0)
    if random.random() < 0.35:
        segs += [(' for ', None), (rand_date_entity() or 'tonight', 'date_expr')]
    return segments_to_example(segs, 'order_food')


# ----------------------------------------------------------------------
# Service add-on templates (intent: request_service)
# ----------------------------------------------------------------------
def _addon_lead():
    return random.choice([
        [('add ', None)], [('i need ', None)], [('request ', None)],
        [('can i get ', None)], [('include ', None)], [('book ', None)],
        [("i'd like to add ", None)], [('please add ', None)], [('i want ', None)],
        [('do you offer ', None)], [('upgrade to ', None)], [('', None)],
    ])


def _addon_seg(addon, qty):
    segs = []
    if qty and addon in ADDON_QTY_TYPES:
        segs += [(qty, 'addon_qty'), (' ', None), (addon, 'addon_type')]
    else:
        segs += [(addon, 'addon_type')]
    return segs


def gen_request_service():
    n = 1 if random.random() < 0.82 else 2
    addons = random.sample(ADDON_TYPES, n)
    segs = _addon_lead()[:]
    for i, addon in enumerate(addons):
        qty = rand_qty(sometimes_none=0.55) if addon in ADDON_QTY_TYPES else None
        segs += _addon_seg(addon, qty)
        if i < n - 1:
            segs += [(random.choice([' and ', ', ', ' plus ']), None)]
    if random.random() < 0.4:
        segs += _route_context_seg(prob=1.0)
    if random.random() < 0.25:
        segs += [(' for ', None), (rand_date_entity() or 'tomorrow', 'date_expr')]
    return segments_to_example(segs, 'request_service')


_GREET = [
    "hi", "hello", "hey", "namaste", "namaskar", "hii", "hey there",
    "hello there", "good morning", "good evening", "hey buddy",
    "hi there", "hello!", "hi, need help", "hey, can you help",
    "namaste ji", "hola", "sup", "yo",
]
_HELP = [
    "help", "what can you do", "how to book", "guide me", "commands",
    "assist me", "what are your features", "how does this work",
    "help me book a bus", "show me options", "what can you do for me",
    "how do i search buses", "explain how to use this",
]
_BOOKINGS = [
    "show my bookings", "my tickets", "booking history", "view my bookings",
    "my trips", "show my bookings please", "where are my tickets",
    "my past bookings", "list my bookings", "see my booked tickets",
    "my journeys", "show my trips",
]
_CANCEL = [
    "cancel my booking", "refund my ticket", "cancel ticket",
    "cancel my trip", "i want to cancel", "refund please",
    "cancel the booking", "cancel and refund", "i want to cancel my ticket",
    "please refund", "cancel my bus ticket",
]


def gen_simple(intent, phrases):
    ex = segments_to_example([(random.choice(phrases), None)], intent)
    # tiny random variation in punctuation
    if random.random() < 0.3:
        ex['text'] = ex['text'] + random.choice(['', ' ?', ' .', '!'])
        ex['tokens'] = tokenize(ex['text'])
        ex['tags'] = ['O'] * len(ex['tokens'])
    return ex


def generate_dataset(n=7000, seed=42, search_share=0.50):
    """Generate a stratified synthetic dataset of n examples across 7 intents.

    Distribution (default): search 50%, order_food 14%, request_service 14%,
    and greet/help/bookings/cancel ~5.5% each. Remaining rows are topped up
    with search examples.
    """
    random.seed(seed)
    examples = []
    n_search = int(n * search_share)
    n_food = int(n * 0.14)
    n_service = int(n * 0.14)
    n_simple = (n - n_search - n_food - n_service) // 4
    for _ in range(n_search):
        examples.append(gen_search())
    for _ in range(n_food):
        examples.append(gen_order_food())
    for _ in range(n_service):
        examples.append(gen_request_service())
    for _ in range(n_simple):
        examples.append(gen_simple('greet', _GREET))
    for _ in range(n_simple):
        examples.append(gen_simple('help', _HELP))
    for _ in range(n_simple):
        examples.append(gen_simple('bookings', _BOOKINGS))
    for _ in range(n_simple):
        examples.append(gen_simple('cancel', _CANCEL))
    # top up to exactly n with search examples
    while len(examples) < n:
        examples.append(gen_search())
    random.shuffle(examples)
    return examples[:n]


# ----------------------------------------------------------------------
# Vocabulary
# ----------------------------------------------------------------------
def build_vocab(examples, min_freq=1):
    counter = Counter()
    for ex in examples:
        counter.update(ex['tokens'])
    vocab = {PAD: 0, CLS: 1, UNK: 2}
    for word, c in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
        if c >= min_freq and word not in vocab:
            vocab[word] = len(vocab)
    return vocab


# ----------------------------------------------------------------------
# PyTorch Dataset + collate
# ----------------------------------------------------------------------
import torch
from torch.utils.data import Dataset


class NLUDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        e = self.examples[i]
        return e['tokens'], e['tags'], e['intent']


def make_collate(vocab):
    cls_id = vocab[CLS]
    unk_id = vocab[UNK]
    pad_id = vocab[PAD]

    def collate(batch):
        max_len = max(len(t) for t, _, _ in batch) + 1  # +1 for [CLS]
        input_ids, attn_mask, slot_ids, intent_ids = [], [], [], []
        for tokens, tags, intent in batch:
            ids = [cls_id] + [vocab.get(t, unk_id) for t in tokens]
            sids = [-100] + [SLOT2ID[t] for t in tags]  # -100 ignored by loss
            length = len(ids)
            pad = max_len - length
            input_ids.append(ids + [pad_id] * pad)
            attn_mask.append([1] * length + [0] * pad)
            slot_ids.append(sids + [-100] * pad)
            intent_ids.append(INTENT2ID[intent])
        return (torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(attn_mask, dtype=torch.bool),
                torch.tensor(slot_ids, dtype=torch.long),
                torch.tensor(intent_ids, dtype=torch.long))

    return collate


def save_vocab(vocab, path):
    with open(path, 'w') as f:
        json.dump({'vocab': vocab,
                   'intents': INTENTS,
                   'slots': SLOTS,
                   'city_aliases': CITY_ALIASES,
                   'meal_items': MEAL_ITEMS,
                   'addon_types': ADDON_TYPES,
                   'addon_qty_types': ADDON_QTY_TYPES}, f, indent=2)


def load_vocab(path):
    with open(path) as f:
        d = json.load(f)
    return d
