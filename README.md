# Емпіричні методи програмної інженерії — практичні роботи

Студент групи ТЦР-41 **Вигівський В.О.**

Python 3.12: numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, statsmodels, PyWavelets.

| Папка | Робота | Основні файли |
|---|---|---|
| `PR-1` | ПР-1 (1.1, 1.2): попередня обробка та контрольована класифікація даних, варіант 3 | `LR_1_task_1.py` … `LR_1_task_6.py`, `utilities.py`, результати `out_task_N.txt`, рисунки `fig_*.png` |
| `PR-2` | ПР-2.1: віконне та експоненціальне згладжування, вейвлет-скейлограми | `pr2_1_smoothing.py`, `series_D.txt`, `fig_*.png` |
| `PR-2` | ПР-2.2: екстрагування ключових слів, TF-IDF, дисперсійний метод | `make_corpus.py`, `pr2_2_keywords.py`, `stop.txt`, `words.txt` |
| `PR-5` | ПР-5: оцінка надійності ПЗ (Джелінський–Моранда, Гоел–Окумото, MTBF) | `PR5_reliability.ipynb` (відкривається в Google Colab) |
| `KPR` | Комплексна практична робота № 1: емпіричний аналіз метрик ПЗ | `kpr_analysis.py`, `software_metrics.csv`, `empirical_analysis_plots.png` |

Запуск: перейти в папку роботи та виконати `python <файл>.py`.

Примітки:
- `PR-2/corpus.json` (масив документів для ПР-2.2) не додано: він формується скриптом `make_corpus.py` з методичних матеріалів курсу.
- Дані `PR-1/data_multivar_nb.txt` та `PR-1/data_metrics.csv` — відкриті навчальні набори даних, на які посилається методичка.
