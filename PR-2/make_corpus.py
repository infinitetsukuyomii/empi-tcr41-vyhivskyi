# Формування масиву документів (замінник вибірки Elasticsearch/Kibana).
# Документи - абзаци методичних матеріалів курсу; формат як у відповіді Elasticsearch
# ("_source": {"title": ..., "textBody": ...}); відбір - за запитом, подібно до multi_match.
import json
import re
import sys
from pypdf import PdfReader

src = sys.argv[1]          # папка з методичками
query = sys.argv[2] if len(sys.argv) > 2 else 'даних'

docs = []


def add(title, text):
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) > 80:
        docs.append({'title': title, 'textBody': text})


with open(src + '/pr1.txt', encoding='utf-8') as f:
    for i, par in enumerate(f.read().split('\n')):
        add('ПР-1, абзац %d' % (i + 1), par)

for name, label in (('pr2.pdf', 'ПР-2'), ('pr5.pdf', 'ПР-5'), ('CPR_EMPI.pdf', 'КПР')):
    for p, page in enumerate(PdfReader(src + '/' + name).pages):
        txt = page.extract_text() or ''
        for j, par in enumerate(re.split(r'\.\s*\n', txt)):
            add('%s, с.%d, фрагмент %d' % (label, p + 1, j + 1), par)

q = query.lower()
hits = [d for d in docs if re.search(r'(?<!\w)' + re.escape(q) + r'(?!\w)',
                                     (d['title'] + ' ' + d['textBody']).lower())]
out = {'hits': {'total': {'value': len(hits)},
                'hits': [{'_index': 'empi', '_id': str(i), '_source': d} for i, d in enumerate(hits)]}}
with open('corpus.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('documents in collection:', len(docs), '; selected by query "%s":' % query, len(hits))
