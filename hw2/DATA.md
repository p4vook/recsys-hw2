# Данные для Домашнего задания 2

**Студент:** Калугин Павел Евгеньевич

## Исходный датасет

Используется открытый датасет Яндекс Дзена:
- Ссылка на архив: [zen_dataset.tar.gz (Dropbox)](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0)

После распаковки архива в `hw2/data/zen_dataset/` находятся файлы:
- `user_ratings.gz` — взаимодействия пользователей (`userId`, `trainRatings`, `testRatings` с бинарными оценками `0` и `1`).
- `item_meta.gz` — текстовые метаданные объектов (`itemId`, `title`, `content`).
- `item_counts.csv` — частоты объектов.

## Инструкция по скачиванию и подготовке данных

```bash
mkdir -p hw2/data
curl -L "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1" -o hw2/data/zen_dataset.tar.gz
tar -xzf hw2/data/zen_dataset.tar.gz -C hw2/data
```

Подробное описание воспроизводимой подвыборки, разбиения `trainRatings` на `history` / `attr_train` / `val` и статистики до/после фильтрации фиксируются в `hw2/experiments.ipynb` и обновляются после прогона экспериментов.
