# BusYatra NLU — Trainable Booking Assistant Model

A real **PyTorch transformer** that understands natural-language bus-booking
queries, including **food-court orders** and **service add-ons**. It does
**joint intent classification + slot filling (BIO tagging)**, so a sentence
like

> "get me a chicken biryani and two tea for tonight"

is decoded into structured data the booking app can act on:

```json
{
  "intent": "order_food",
  "meals": [
    {"item": "chicken biryani", "qty": 1},
    {"item": "tea",             "qty": 2}
  ],
  "date_iso": "2026-11-22"
}
```

This is the trainable "brain" behind the BusYatra chat assistant.

---

## What's new (this version)

The model was extended with two feature areas you asked for:

1. **Food court — order meals/snacks** for a journey
   (`order_food` intent): veg thali, chicken biryani, masala dosa, tea,
   coffee, samosa, lassi, water bottle, … 33 items. Quantities are paired
   to the correct item even in multi-item orders
   (*"a chicken biryani and two tea"* → 1× biryani, 2× tea).

2. **Service system — add-ons** (`request_service` intent): wheelchair
   assistance, extra baggage, travel insurance, blanket, preferred seat,
   window/aisle seat, priority boarding, lounge access, … 15 add-on types,
   some with quantities (*"2 extra baggage and travel insurance"*).

The model now covers **7 intents** and **17 BIO slot labels** (was 5 / 9).

## What's in this package

| file | purpose |
|---|---|
| `nlu/__init__.py` | package marker |
| `nlu/data.py` | domain constants, catalogs (cities/meals/add-ons), tokenizer, **synthetic dataset generator**, vocab builder, PyTorch `Dataset` + collate |
| `nlu/model.py` | `JointNLU` — transformer encoder + intent head + slot head |
| `train.py` | training loop (saves `busyatra_nlu.pt` + `vocab.json`) |
| `evaluate.py` | intent accuracy, slot entity F1, joint exact-match → `evaluation_report.md` |
| `infer.py` | load checkpoint, predict a query → structured entities (cities/dates/pax/meals/add-ons) |
| `robustness.py` | probes the model on **novel** phrasings not seen in training |
| `nlu_ckpt/busyatra_nlu.pt` | **trained weights** (648k params) |
| `nlu_ckpt/vocab.json` | word vocab + label maps + city/meal/add-on catalogs |
| `nlu_ckpt/history.json` | per-epoch training loss |
| `nlu_ckpt/dataset_sample.json` | 50 example training rows |
| `nlu_ckpt/evaluation_report.md` | full metrics + sample predictions + robustness table |

## Architecture

```
tokens → Embedding(vocab,128) + learned positional embedding
       → TransformerEncoder(3 layers, 4 heads, dim=128, GELU, pre-norm)
       ├─ [CLS] token → LayerNorm → Linear → intent logits   (7 intents)
       └─ each token  → LayerNorm → Linear → slot logits      (17 BIO labels)
loss = CrossEntropy(intent) + CrossEntropy(slots, ignore_index=-100)
```

**647,960 parameters** — small enough to train on a laptop CPU in ~2.5 minutes.

## Intents & slots

- **Intents (7):** `search`, `order_food`, `request_service`, `greet`,
  `help`, `bookings`, `cancel`
- **Slots (BIO, 17 labels):**
  - `from_city`, `to_city` — route
  - `date_expr` — today / tomorrow / friday / 25 nov / next monday …
  - `pax_num` — passenger count
  - `meal_item`, `meal_qty` — food order (item + quantity, paired)
  - `addon_type`, `addon_qty` — service add-on (type + quantity, paired)

## Example output

```
Query   : i need 2 extra baggage and travel insurance
Intent  : request_service
Add-ons : 2x extra baggage, 1x travel insurance

Query   : add 2 veg thali for my delhi to mumbai trip
Intent  : order_food
From    : Delhi  To: Mumbai
Meals   : 2x veg thali
```

## How to use

```bash
# 1. (re)train — ~2.5 min on CPU
python train.py --epochs 20 --n 7000

# 2. evaluate on the held-out test split
python evaluate.py --n 7000

# 3. predict a single query
python infer.py "get me a chicken biryani and two tea for tonight"

# 4. interactive REPL
python infer.py --interactive

# 5. run the demo suite (search + food + add-ons + support)
python infer.py

# 6. probe generalization on novel phrasings
python robustness.py
```

> Requires: `pip install torch` (CPU build is fine). No GPU needed.

## Results

**In-distribution test set (700 examples):**
intent accuracy **100%**, slot F1 **99.6%**, joint exact-match **98.4%**.
(The generator is templated, so held-out splits are relatively easy — this
confirms training converges and decoding is correct.)

**Novel phrasings (23 out-of-template queries):** **83%** fully correct,
now spanning search, food orders, and service add-ons. The model generalizes
to phrases it never saw in training, e.g.:
- *"my grandmother needs wheelchair help for the chennai trip"* →
  `request_service`, add-on `wheelchair assistance` ✅
- *"grab me 2 chicken biryani for the ride to pune"* →
  `order_food`, `2x chicken biryani`, To `Pune` ✅
- *"throw in travel insurance and a window seat please"* →
  `request_service`, `1x travel insurance, 1x window seat` ✅

Failures are **data-coverage gaps**, not architecture limits:
- *"book 5 seats bombay to poona tmrw"* → misread as `order_food` (the
  word *book* + *5 seats* looks like a food order to the model);
- *"add 2 more baggage …"* → *more* between qty and item breaks tagging;
- *"madras to banglore"* → *banglore* (typo) has no alias, unresolved.

See `nlu_ckpt/evaluation_report.md` for the full table.

## How to make it better (next steps)

1. **More / messier data** — add real user queries, typos, code-mixed
   Hinglish/Tamil/Telugu. Replace the templated generator with a mix of
   templates + paraphrased real logs. This alone fixes most ⚠️ rows.
2. **Add aliases & a negative lexicon** — extend city aliases
   (poona→Pune, banglore→Bangalore) and add non-city/non-item words so bus
   types (volvo/sleeper), qualifiers (cheapest/fastest) and verbs
   (travel/ride) are never tagged as entities.
3. **Subword tokenizer** — swap the word-level tokenizer for BPE/WordPiece
   so typos and unseen words still tokenize.
4. **Pretrained encoder** — fine-tune a small transformer (DistilBERT,
   MiniLM, or IndicBERT for Indian languages) instead of training from
   scratch. Far better generalization, still CPU-trainable.
5. **Function-calling LLM layer** — once slot extraction is solid, wrap a
   generative LLM around it for conversational replies and multi-turn
   booking, calling the NLU + booking/food/add-on APIs as tools.

## Integration with the BusYatra web app

`infer.py`'s `NLUInferer.predict(query)` returns the structured dict shown
above. To serve it to the static HTML assistant, wrap it in a tiny
Flask/FastAPI endpoint:

```python
# server.py
from flask import Flask, request, jsonify
from infer import NLUInferer
app = Flask(__name__)
nlu = NLUInferer("nlu_ckpt/busyatra_nlu.pt", "nlu_ckpt/vocab.json")

@app.post("/api/nlu")
def nlu_api():
    r = nlu.predict(request.json["query"])
    return jsonify({
        "intent": r["intent"],
        "from_city": r["from_city"], "to_city": r["to_city"],
        "date_iso": r["date_iso"], "passengers": r["passengers"],
        "meals": r["meals"], "addons": r["addons"],
    })
```

Then the chat panel `POST`s the user's message and acts on the returned
intent + slots — searching buses, opening My Bookings, **adding meals to
the booking**, **attaching service add-ons**, etc. — replacing the
rule-based parser in `busyatra.html` with this trained model.
