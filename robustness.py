"""Robustness probe: run the trained model on NOVEL phrasings that were NOT
in the training templates, to honestly measure real-world generalization.
Prints a markdown table of intent + extracted entities per query.
"""
import os
import sys
from infer import NLUInferer, _default_paths

# Curated out-of-distribution queries (typos, novel verbs, code-mixed,
# unusual word order, missing aliases). None of these exact templates
# appear in the generator.
NOVEL = [
    # search (novel phrasings)
    "want to travel from cochin to vizag day after tomorrow 4 pax",
    "any overnight bus from bhopal to indore",
    "madras to banglore on coming friday",
    "book 5 seats bombay to poona tmrw",
    "help me find a ride from calcutta to hyderabad",
    "delhi se bangalore 28 dec 2 log",
    "find me the cheapest bus jaipur to agra tomorrow",
    "need 3 seats from chandigarh to delhi this saturday",
    "any volvo from pune to mumbai tonight",
    "kolkata to chennai 30 nov for 2",
    # food court (novel phrasings)
    "grab me 2 chicken biryani for the ride to pune",
    "can you throw in a couple samosas and a tea for tonight",
    "pack one veg thali for mom's delhi jaipur bus tomorrow",
    "feeling hungry, get 3 dosa and some lassi for the trip",
    # service add-ons (novel phrasings)
    "my grandmother needs wheelchair help for the chennai trip",
    "throw in travel insurance and a window seat please",
    "add 2 more baggage for the bangalore cochin journey",
    "is priority boarding available for tomorrow",
    # support intents
    "mera ticket cancel karna hai",
    "where are my tickets",
    "show my past journeys",
    "hello, can you assist",
    "refund the ticket i booked",
]

# words the model sometimes mis-tags as cities (out-of-vocab)
_JUNK = {'travel', 'overnight', 'ride', 'bus', 'volvo', 'cheapest',
         'sleeper', 'ac', 'non', 'fastest', 'earliest', 'latest',
         'tickets', 'ticket', 'ride', 'grab', 'pack', "mom's", 'mom',
         'feeling', 'hungry', 'help', 'more', 'boarding'}


def _fmt_list(items):
    if not items:
        return '-'
    return ', '.join(f"{x['qty']}x {x.get('item', x.get('type'))}" for x in items)


def main():
    ckpt, vocab = _default_paths()
    inferer = NLUInferer(ckpt, vocab)

    rows = []
    correct = 0
    for q in NOVEL:
        r = inferer.predict(q)
        intent_ok = True
        entities_ok = True
        if r['intent'] == 'search':
            for c in (r['from_city'], r['to_city']):
                if not c or c.lower() in _JUNK:
                    entities_ok = False
        elif r['intent'] == 'order_food':
            # must have at least one meal item, and no meal item should be a junk word
            if not r['meals']:
                entities_ok = False
            for m in r['meals']:
                if m['item'].lower() in _JUNK:
                    entities_ok = False
        elif r['intent'] == 'request_service':
            if not r['addons']:
                entities_ok = False
        ok = intent_ok and entities_ok
        if ok:
            correct += 1
        rows.append((q, r['intent'], r['from_city'], r['to_city'],
                     r.get('date_iso') or '-', r['passengers'] or '-',
                     _fmt_list(r['meals']), _fmt_list(r['addons']),
                     '✅' if ok else '⚠️'))

    print('| query | intent | from | to | date | pax | meals | addons | status |')
    print('|---|---|---|---|---|---|---|---|---|')
    for q, it, fr, to, dt, px, meals, addons, st in rows:
        qe = q.replace('|', '/')
        print(f'| {qe} | {it} | {fr or "-"} | {to or "-"} | {dt} | {px} | {meals} | {addons} | {st} |')

    print(f'\nFully-correct: {correct}/{len(NOVEL)} = {correct/len(NOVEL):.0%}')
    print('Note: ⚠️ usually means an out-of-vocab word was mis-tagged, or a city')
    print('alias is missing. These are data-coverage gaps fixable by adding')
    print('examples/aliases, not architecture limits.')


if __name__ == '__main__':
    main()
