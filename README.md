# Планирование последовательности интенций поверх замороженных FB-представлений

High-level контроллер, который рассуждает о **последовательности** интенций, а не об одной.
Бейзлайн — single-intention контроллер `modules_high_actor` из чекпоинтов
([FB π-Switch](https://github.com/stestoKTH/switching-successor-measures)).

Ничего не обучается. Метод читает замороженные `F`, `B`, `π_l` и оффлайн-датасет, и строит
поверх них поиск по графу интенций.

Отчёт с результатами и анализом — [REPORT.md](REPORT.md).

## Результаты

`antmaze-medium-navigate-v0`, 5 задач × 50 эпизодов × 3 сида, одинаковые стартовые
состояния у всех политик:

| политика | success |
|---|---|
| single-intention (бейзлайн) | 0.780 ± 0.015 |
| plan-high (наш) | 0.776 ± 0.016 |
| direct-latent (без иерархии) | 0.669 ± 0.022 |

Ничья по среднему; на самой длинной задаче (task4) — 0.70 против 0.63, на коротких
планировщик проигрывает. На `antmaze-large-navigate-v0` метод проигрывает бейзлайну
(0.378). Разбор причин, абляции и диагностика метрики расстояния — в
[REPORT.md](REPORT.md).

## Метод коротко

Вершины графа — состояния из оффлайн-датасета; `B(s)` превращает состояние в интенцию,
ведущую к нему. Три компонента:

**1. Расстояние в шагах.** `M(s, z_g) = ⟨F(s, z_g), B(g)⟩` — дисконтированная плотность
посещений, её масштаб зависит от цели и плотности данных. Значение нормируется на высокий
квантиль `M(·, z_g)` по референсной выборке, а нормированная величина переводится в число
шагов монотонной кривой, подогнанной по парам `(s_t, s_{t+Δ})` из оффлайн-данных с
известным Δ. Формула `log(ρ)/log(γ)` ошибается до 40%, а веса рёбер складываются вдоль
пути — смещение накапливается.

**2. Граф интенций.** Вершины — ~300 состояний, выбранных k-means по `B(s)`; интенция
вершины — центр кластера. Ребро остаётся, только если достижимость выше порога **в обе
стороны**: односторонние «срезы» — это места, где мера выдумывает проходы сквозь стены.
Вес ребра — калиброванное число шагов.

**3. Планирование.** `z_task` выводится zero-shot из наград на оффлайн-состояниях (та же
процедура, что у бейзлайна). Цель добавляется отдельной вершиной, соединённой только с
достижимыми вершинами; один запуск Дейкстры даёт для каждой вершины стоимость до цели и
следующую вершину маршрута. Агент входит в маршрут там, где
`шаги(состояние → вершина) + стоимость(вершина → цель)` минимальна, и исполняет интенции по
одной. Прямое исполнение `z_task` остаётся кандидатом и побеждает, когда дешевле.

Подцель отдаётся либо напрямую в `π_l` (`plan`), либо в замороженный `modules_high_actor`
(`plan-high`) — тогда планировщик отвечает за «куда дальше», а обученный контроллер за
«как туда добраться».

Ограничения задания соблюдены: генеративной модели состояний или траекторий нет,
дополнительного взаимодействия со средой нет, `F`, `B`, `π_l` не переобучались.

## Установка

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # нужен Python 3.11
pip install -r requirements.txt
bash scripts/download_checkpoints.sh                    # -> checkpoints/fb-test/*
```
Датасет OGBench скачивается сам при первом запуске в `~/.ogbench/data` (~250 МБ для
`antmaze-medium-navigate-v0`).

## Запуск

```bash
# основное сравнение: наш метод против single-intention бейзлайна
python scripts/evaluate.py --policies single,direct --episodes 50 --seeds 10,11,12 \
    --out results/baseline_medium.json
python scripts/evaluate.py --policies plan --executor high --episodes 50 --seeds 10,11,12 \
    --num_nodes 300 --min_ratio 0.5 --hold_steps 60 --out results/main_planhigh_medium.json

# насколько хороша FB-метрика расстояния (проверка против настоящих расстояний в лабиринте)
python scripts/diagnose_distance.py

# картинки: граф, траектории с подцелями, карты стоимости, калибровка
python scripts/visualise.py
python scripts/plot_calibration.py

# абляции: без графа, без калибровки, другой исполнитель, другие интенции
python scripts/ablations.py --seeds 10,11,12 --episodes 25

# перебор гиперпараметров (только на тюнинг-сидах)
python scripts/sweep.py --episodes 20 --seed 0 --executor high
python scripts/tune_param.py --param plan_below_ratio --values 0.0,0.35 --seeds 0,1,2

# парное сравнение двух политик по одинаковым стартовым состояниям
python scripts/compare.py results/baseline_medium.json results/main_planhigh_medium.json \
    --policy plan-high

# forward pass совпадает с референсной flax-реализацией
python tests/test_modules.py

# сборка таблицы результатов
python scripts/summarise.py "results/*.json"
```

Более сложные лабиринты — с соответствующим чекпоинтом:

```bash
python scripts/evaluate.py --env antmaze-large-navigate-v0 \
    --checkpoint checkpoints/fb-test/large --policies plan --executor high \
    --episodes 50 --seeds 10,11,12
```

Графы и калибровки кэшируются в `results/cache` (ключ — чекпоинт, сид, параметры графа);
удалите каталог, чтобы пересобрать.

## Структура

```
fbplan/modules.py      forward pass замороженных FB-сетей на чистом JAX
fbplan/fb.py           successor measures, low-level политика, frozen high-level контроллер
fbplan/distance.py     мера -> шаги: нормировка и калибровка по оффлайн-парам
fbplan/graph.py        граф интенций и кратчайшие пути до цели
fbplan/policies.py     бейзлайн, direct-latent абляция и планировщик
fbplan/data.py         среда/датасет, релейблинг наград, zero-shot латенты задач
fbplan/evaluation.py   прогоны эпизодов и агрегация
scripts/               evaluate, sweep, ablations, tune_param, diagnose, visualise,
                       plot_calibration, compare, summarise, download_checkpoints
tests/test_modules.py  проверка эквивалентности референсным flax-модулям
```

Деталь про оценку: OGBench возмущает стартовое состояние **глобальным** генератором numpy и
игнорирует seed, переданный в `reset()`. `fbplan/evaluation.py` фиксирует его, поэтому все
политики стартуют из одинаковых состояний и сравнение получается парным.
