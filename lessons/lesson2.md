# Урок 2: Работа с эмбеддингами и продвинутые функции Qdrant

## Эмбеддинги: основы

Эмбеддинги - это числовые представления данных в многомерном пространстве, где близость векторов отражает семантическую близость данных. В контексте NLP, эмбеддинги преобразуют слова, предложения или документы в векторы фиксированной длины.

### Типы эмбеддингов

1. **Word Embeddings**: Word2Vec, GloVe - представляют отдельные слова
2. **Sentence Embeddings**: Sentence-BERT, Universal Sentence Encoder - представляют целые предложения
3. **Document Embeddings**: Doc2Vec - представляют целые документы
4. **Мультимодальные эмбеддинги**: CLIP для изображений и текста

## Генерация эмбеддингов

### С использованием Sentence Transformers

```python
from sentence_transformers import SentenceTransformer

# Загрузка модели
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# Генерация эмбеддингов для предложений
sentences = [
    "Привет, как дела?",
    "Здравствуйте, как вы себя чувствуете?",
    "Какая сегодня погода?",
    "Солнечно и тепло"
]

embeddings = model.encode(sentences)

print(f"Размерность эмбеддингов: {len(embeddings[0])}")
print(f"Количество эмбеддингов: {len(embeddings)}")
```

### С использованием FastEmbed (встроенный в Qdrant)

```python
from qdrant_client import QdrantClient

client = QdrantClient(":memory:")

# Получение эмбеддингов через встроенный механизм
documents = [
    "Привет, как дела?",
    "Здравствуйте, как вы себя чувствуете?",
    "Какая сегодня погода?",
    "Солнечно и тепло"
]

embeddings = client.get_fastembed_vector_params(
    documents=documents,
    model_name="BAAI/bge-small-en-v1.5"
)
```

## Создание коллекции для текстовых данных

```python
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

client = QdrantClient(":memory:")

# Создание коллекции с параметрами для текстовых эмбеддингов
client.create_collection(
    collection_name="text_collection",
    vectors_config=VectorParams(
        size=384,  # Размерность эмбеддингов от MiniLM
        distance=Distance.COSINE  # Косинусное расстояние для текста
    )
)
```

## Индексация текстовых документов

```python
from qdrant_client.models import PointStruct
import uuid

# Текстовые документы для индексации
documents = [
    {
        "id": str(uuid.uuid4()),
        "text": "Qdrant - это векторная база данных для поиска схожих объектов.",
        "category": "technology",
        "author": "John Doe"
    },
    {
        "id": str(uuid.uuid4()),
        "text": "Python - популярный язык программирования для машинного обучения.",
        "category": "programming",
        "author": "Jane Smith"
    },
    {
        "id": str(uuid.uuid4()),
        "text": "Машинное обучение позволяет компьютерам учиться без явного программирования.",
        "category": "AI",
        "author": "Alice Johnson"
    }
]

# Генерация эмбеддингов (предполагаем, что у нас есть модель)
# embeddings = model.encode([doc["text"] for doc in documents])

# Для примера используем случайные векторы
import numpy as np
np.random.seed(42)
embeddings = [np.random.rand(384).tolist() for _ in documents]

# Создание точек для коллекции
points = [
    PointStruct(
        id=idx,
        vector=embedding,
        payload=document
    )
    for idx, (document, embedding) in enumerate(zip(documents, embeddings))
]

# Загрузка точек в коллекцию
client.upsert(
    collection_name="text_collection",
    wait=True,
    points=points
)
```

## Семантический поиск

```python
# Поиск похожих документов
query_text = "Какие технологии используются в машинном обучении?"
# query_embedding = model.encode(query_text)

# Для примера используем случайный вектор
query_embedding = np.random.rand(384).tolist()

search_result = client.query_points(
    collection_name="text_collection",
    query=query_embedding,
    limit=3,
    with_payload=True
)

print("Результаты семантического поиска:")
for hit in search_result.points:
    print(f"Score: {hit.score:.4f}")
    print(f"Text: {hit.payload['text']}")
    print(f"Category: {hit.payload['category']}")
    print("---")
```

## Расширенная фильтрация

### Комплексные фильтры

```python
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range

# Фильтр по категории и диапазону значений
complex_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchValue(value="technology")
        )
    ],
    should=[
        FieldCondition(
            key="author",
            match=MatchValue(value="John Doe")
        ),
        FieldCondition(
            key="author",
            match=MatchValue(value="Jane Smith")
        )
    ],
    must_not=[
        FieldCondition(
            key="text",
            match=MatchValue(value="deprecated")
        )
    ]
)

# Поиск с комплексным фильтром
filtered_results = client.query_points(
    collection_name="text_collection",
    query=query_embedding,
    query_filter=complex_filter,
    limit=5
)
```

### Фильтрация по диапазонам

```python
# Фильтр по числовым диапазонам
range_filter = Filter(
    must=[
        FieldCondition(
            key="payload.date",
            range=Range(
                gte="2023-01-01",
                lt="2024-01-01"
            )
        )
    ]
)
```

## Работа с несколькими векторами (Multi-vector)

```python
# Создание коллекции с несколькими векторами
from qdrant_client.models import VectorParams, VectorParamsDiff

client.create_collection(
    collection_name="multi_vector_collection",
    vectors_config={
        "text": VectorParams(size=384, distance=Distance.COSINE),
        "image": VectorParams(size=512, distance=Distance.COSINE)
    }
)

# Добавление точек с несколькими векторами
multi_vector_point = PointStruct(
    id=1,
    vector={
        "text": np.random.rand(384).tolist(),
        "image": np.random.rand(512).tolist()
    },
    payload={
        "description": "Пример мультимодального объекта",
        "tags": ["example", "multimodal"]
    }
)

client.upsert(
    collection_name="multi_vector_collection",
    points=[multi_vector_point]
)
```

## Поиск с реконфигурацией (Search Re-scoring)

```python
from qdrant_client.models import RecommendRequest, ContextExamplePair, LookupLocation

# Рекомендации на основе существующих точек
recommend_result = client.recommend(
    collection_name="text_collection",
    positive=[1, 2],
    negative=[3],
    limit=5,
    using="text"  # указываем имя вектора для поиска
)

# Контекстный поиск
context_result = client.discover(
    collection_name="text_collection",
    target=np.random.rand(384).tolist(),
    context=[
        ContextExamplePair(
            positive=1,
            negative=3
        )
    ],
    limit=5
)
```

## Группировка результатов

```python
from qdrant_client.models import GroupsResult

# Группировка результатов по полю
groups_result = client.query_points_groups(
    collection_name="text_collection",
    query=query_embedding,
    group_by="category",
    limit=3,
    group_size=2
)

print("Группированные результаты:")
for group in groups_result.groups:
    print(f"Группа: {group.key}")
    for hit in group.hits:
        print(f"  - {hit.payload['text']} (score: {hit.score:.4f})")
```

## Практическое задание

1. Установите библиотеку sentence-transformers
2. Создайте коллекцию для хранения текстовых документов (размерность 384)
3. Проиндексируйте не менее 10 текстовых документов на русском языке
4. Реализуйте семантический поиск по запросу пользователя
5. Добавьте фильтрацию по категориям документов
6. Реализуйте группировку результатов по категориям

## Советы по оптимизации

1. **Выбор модели эмбеддинга**: Для русскоязычных текстов лучше подходят multilingual модели или специализированные русские модели
2. **Размер батча при загрузке**: Оптимальный размер батча 50-100 точек
3. **Индексы для больших коллекций**: Используйте HNSW с правильными параметрами
4. **Кэширование эмбеддингов**: Сохраняйте эмбеддинги для часто используемых текстов

## Распространенные проблемы и решения

1. **Низкая точность поиска**: Попробуйте другую модель эмбеддинга или метрику расстояния
2. **Медленная загрузка данных**: Увеличьте размер батча или используйте параллельную загрузку
3. **Высокое потребление памяти**: Используйте скалярное квантование или продуктное квантование
4. **Проблемы с фильтрацией**: Проверьте соответствие типов данных в фильтрах

## Заключение

В этом уроке мы рассмотрели работу с эмбеддингами, создание коллекций для текстовых данных, расширенную фильтрацию и группировку результатов. В следующем уроке мы изучим оптимизацию производительности и масштабирование Qdrant.