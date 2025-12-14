# Урок 1: Введение в Qdrant и основы векторных баз данных

## Что такое Qdrant?

Qdrant - это векторная база данных, разработанная специально для хранения, поиска и управления векторными представлениями данных. Она используется в различных приложениях искусственного интеллекта, таких как:

- Семантический поиск
- Рекомендательные системы
- Чат-боты и ассистенты
- Анализ схожести контента
- Кластеризация данных

## Основные концепции векторных баз данных

### Векторы

Вектор - это математическая структура, представляющая данные в многомерном пространстве. Например, текст может быть преобразован в вектор из 768 чисел с помощью моделей типа BERT.

### Поиск ближайших соседей (Nearest Neighbor Search)

Это основная операция в векторных базах данных - нахождение наиболее похожих векторов к заданному запросу.

### Расстояние между векторами

Для определения схожести используются различные метрики расстояния:
- Евклидово расстояние
- Косинусное расстояние
- Манхэттенское расстояние
- Точечное произведение

## Архитектура Qdrant

Qdrant состоит из следующих компонентов:

1. **Storage Engine** - движок хранения векторов и полезной нагрузки
2. **Indexing Engine** - движок индексации для быстрого поиска
3. **Query Engine** - движок выполнения запросов
4. **API Layer** - RESTful API и gRPC интерфейсы

## Установка Qdrant

### Локальная установка

#### Docker (рекомендуемый способ)

```bash
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant
```

#### Установка через pip

```bash
pip install qdrant-client
```

## Первое приложение на Python

Давайте создадим простое приложение, которое демонстрирует основные возможности Qdrant.

### Подключение к Qdrant

```python
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

# Подключение к локальному экземпляру Qdrant
client = QdrantClient(host="localhost", port=6333)

# Или использование in-memory режима для тестирования
# client = QdrantClient(":memory:")
```

### Создание коллекции

```python
# Создание коллекции с параметрами векторов
client.create_collection(
    collection_name="test_collection",
    vectors_config=VectorParams(size=4, distance=Distance.DOT)
)
```

### Добавление точек в коллекцию

```python
from qdrant_client.models import PointStruct

# Добавление нескольких точек
points = [
    PointStruct(
        id=1,
        vector=[0.05, 0.61, 0.76, 0.74],
        payload={
            "city": "Berlin",
            "country": "Germany",
            "population": 3645000
        }
    ),
    PointStruct(
        id=2,
        vector=[0.19, 0.81, 0.75, 0.11],
        payload={
            "city": "Paris",
            "country": "France",
            "population": 2161000
        }
    ),
    PointStruct(
        id=3,
        vector=[0.36, 0.55, 0.47, 0.94],
        payload={
            "city": "Moscow",
            "country": "Russia",
            "population": 12600000
        }
    )
]

# Загрузка точек в коллекцию
operation_info = client.upsert(
    collection_name="test_collection",
    wait=True,
    points=points
)

print(operation_info)
```

### Поиск похожих точек

```python
# Поиск ближайших соседей
search_result = client.query_points(
    collection_name="test_collection",
    query=[0.2, 0.1, 0.9, 0.7],
    limit=3
)

print("Результаты поиска:")
for hit in search_result.points:
    print(f"ID: {hit.id}, Score: {hit.score}")
    print(f"Payload: {hit.payload}")
    print("---")
```

### Фильтрованный поиск

```python
from qdrant_client.models import Filter, FieldCondition, MatchValue

# Поиск с фильтром по стране
search_result = client.query_points(
    collection_name="test_collection",
    query=[0.2, 0.1, 0.9, 0.7],
    query_filter=Filter(
        must=[
            FieldCondition(
                key="country",
                match=MatchValue(value="Germany")
            )
        ]
    ),
    limit=3
)

print("Фильтрованный поиск по стране Germany:")
for hit in search_result.points:
    print(f"ID: {hit.id}, Score: {hit.score}")
    print(f"Payload: {hit.payload}")
    print("---")
```

### Обновление и удаление точек

```python
from qdrant_client.models import PointIdsList

# Обновление полезной нагрузки точки
client.set_payload(
    collection_name="test_collection",
    payload={
        "visited": True
    },
    points=[1, 2]
)

# Удаление точек
client.delete(
    collection_name="test_collection",
    points_selector=PointIdsList(points=[3])
)
```

## Практическое задание

1. Установите Qdrant локально или используйте in-memory режим
2. Создайте коллекцию с размерностью вектора 10
3. Добавьте не менее 5 точек с произвольными данными
4. Выполните поиск похожих точек
5. Реализуйте фильтрацию по одному из полей полезной нагрузки

## Советы и лучшие практики

1. **Выбор метрики расстояния**: Для текстовых эмбеддингов чаще всего используется косинусное расстояние, для изображений - евклидово.
2. **Размер батча**: При массовой загрузке данных используйте батчи по 100-200 точек для оптимальной производительности.
3. **Индексы**: Для больших коллекций (>100K точек) рекомендуется использовать индексы HNSW для ускорения поиска.
4. **Полезная нагрузка**: Храните только необходимые данные в payload для экономии памяти.

## Возможные ошибки

1. **Несовпадение размерности векторов**: Все векторы в одной коллекции должны иметь одинаковую размерность.
2. **Превышение лимитов памяти**: При работе с большими объемами данных следите за доступной памятью.
3. **Неправильная конфигурация фильтров**: Убедитесь, что ключи в фильтрах соответствуют полям в полезной нагрузке.

## Заключение

В этом уроке мы рассмотрели основы работы с Qdrant - создание коллекций, добавление точек, выполнение поиска и фильтрацию. В следующем уроке мы углубимся в более сложные аспекты работы с векторными базами данных.