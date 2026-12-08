import json
import math
import re

import numpy as np

# ------------------------------------------------------------------
# 1. Отримання масиву документів D (файл corpus.json - відповідь у форматі Elasticsearch)
# ------------------------------------------------------------------
with open('corpus.json', encoding='utf-8') as f:
    res = json.load(f)
docs = [h['_source']['textBody'] for h in res['hits']['hits']]
print('Documents selected by query:', len(docs))


def tokenize(t):
    # усі роздільні символи замінюються пропусками, текст - у верхній регістр,
    # слова з 1-2 літер вилучаються (як у методичці)
    t = re.sub(r'[-–―‖\[\]/?0-9",.()$+»«—:;_…=*\'<>{}#%!&|^~\\“”’]', ' ', t)
    t = t.upper()
    return [w for w in t.split() if len(w) > 2]


# ------------------------------------------------------------------
# 2. Формування словника: tf(t) - абсолютна частота слова в масиві D
# ------------------------------------------------------------------
word = []
for d in docs:
    word += tokenize(d)
word.sort()
d = {}
old = ""
n = 0
for i in range(len(word)):
    if word[i] == old:
        n = n + 1
    else:
        if old:
            d[old] = n
        old = word[i]
        n = 1
d[old] = n
sorted_keys = sorted(d, key=d.get, reverse=True)
print('Tokens:', len(word), '; unique words:', len(d))
print('Top-20 before stop-word filtering:')
print(', '.join('%s:%d' % (w, d[w]) for w in sorted_keys[:20]))

# ------------------------------------------------------------------
# 3. Вибір M найвагоміших слів, що не входять до стоп-словника
# ------------------------------------------------------------------
with open('stop.txt', encoding='utf-8') as f:
    stop = set(f.read().upper().split('\n'))
M = 50
j = 1
top = []
print('\nTop-%d keywords (w(t) = sum_d tf(t,d)):' % M)
for w in sorted_keys:
    if w not in stop:
        top.append((w, d[w]))
        print(j, w, d[w])
        j = j + 1
        if j > M:
            break
with open('words.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join('%d %s' % (c, w) for w, c in top))

# ------------------------------------------------------------------
# 4. Самостійна робота: модуль підрахунку ваги слів іншими методами
# ------------------------------------------------------------------
doc_tokens = [[w for w in tokenize(x) if w not in stop] for x in docs]
Nd = len(doc_tokens)


def vyhivskyi_tfidf(word_):
    # w(t) = sum_d tf(t,d) * log(N / df(t))
    df = sum(1 for dt in doc_tokens if word_ in dt)
    tf = sum(dt.count(word_) for dt in doc_tokens)
    return tf * math.log(Nd / df) if df else 0.0


stream = [w for dt in doc_tokens for w in dt]       # увесь масив як один потік слів


def vyhivskyi_dispersion(word_):
    # дисперсійний метод: sigma = std(інтервалів між появами слова) / mean(інтервалів);
    # sigma > 1 - слово зустрічається "кластерами" (значуще), sigma ~ 1 - рівномірно/випадково
    pos = [i for i, w in enumerate(stream) if w == word_]
    if len(pos) < 3:
        return 0.0
    gaps = np.diff(pos)
    return float(np.std(gaps) / np.mean(gaps))


cand = [w for w, c in d.items() if w not in stop and c >= 5]
tfidf = sorted(cand, key=vyhivskyi_tfidf, reverse=True)[:15]
disp = sorted(cand, key=vyhivskyi_dispersion, reverse=True)[:15]
print('\nTop-15 by TF-IDF:')
print(', '.join('%s:%.1f' % (w, vyhivskyi_tfidf(w)) for w in tfidf))
print('\nTop-15 by dispersion method (sigma, words with tf >= 5):')
print(', '.join('%s:%.2f' % (w, vyhivskyi_dispersion(w)) for w in disp))

