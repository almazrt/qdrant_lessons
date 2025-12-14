# Урок 3: Оптимизация производительности и масштабирование Qdrant

## Оптимизация производительности

### Индексация

Qdrant использует алгоритм HNSW (Hierarchical Navigable Small World) для эффективного поиска ближайших соседей. Правильная настройка параметров индексации критически важна для достижения оптимальной производительности.

#### Параметры HNSW

```python
from qdrant_client.models import HnswConfigDiff

# Настройка параметров HNSW
hnsw_config = HnswConfigDiff(
    m=16,              # Количество соседей в графе
    ef_construct=100,  # Размер поиска при построении графа
    full_scan_threshold=10000  # Порог для перехода к полному сканированию
)

client.create_collection(
    collection_name="optimized_collection",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    hnsw_config=hnsw_config
)
```

### Квантование

Квантование уменьшает использование памяти за счет снижения точности представления векторов.

#### Скалярное квантование

```python
from qdrant_client.models import ScalarQuantization, ScalarQuantizationConfig, ScalarType

# Создание коллекции со скалярным квантованием
client.create_collection(
    collection_name="quantized_collection",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    quantization_config=ScalarQuantization(
        scalar=ScalarQuantizationConfig(
            type=ScalarType.INT8,
            quantile=0.99,
            always_ram=True
        )
    )
)
```

#### Продуктное квантование

```python
from qdrant_client.models import ProductQuantization, ProductQuantizationConfig

# Создание коллекции с продуктным квантованием
client.create_collection(
    collection_name="pq_collection",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    quantization_config=ProductQuantization(
        product=ProductQuantizationConfig(
            compression=CompressionRatio.X32,
            always_ram=True
        )
    )
)
```

## Масштабирование

### Горизонтальное масштабирование

Qdrant поддерживает горизонтальное масштабирование через шардинг.

#### Создание коллекции с шардингом

```python
from qdrant_client.models import ShardKeySelector

# Создание коллекции с настройками шардинга
client.create_collection(
    collection_name="sharded_collection",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    shard_number=6,  # Количество шардов
    replication_factor=2,  # Фактор репликации
    write_consistency_factor=1  # Фактор согласованности записи
)
```

### Вертикальное масштабирование

Для вертикального масштабирования можно увеличить ресурсы одного узла:

- Больше оперативной памяти
- Более быстрые процессоры
- SSD накопители

## Настройка производительности

### Оптимизация батчевой загрузки

```python
from qdrant_client.models import PointStruct
import numpy as np

def batch_upload_points(client, collection_name, points, batch_size=100):
    """Загрузка точек батчами для оптимальной производительности"""
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(
            collection_name=collection_name,
            points=batch,
            wait=False  # Не ждать завершения операции
        )
        print(f"Загружено {min(i + batch_size, len(points))}/{len(points)} точек")

# Генерация большого количества точек для примера
documents = [f"Документ {i}" for i in range(1000)]
embeddings = [np.random.rand(384).tolist() for _ in documents]

points = [
    PointStruct(
        id=i,
        vector=embedding,
        payload={"text": doc}
    )
    for i, (doc, embedding) in enumerate(zip(documents, embeddings))
]

# Загрузка точек с оптимизацией
batch_upload_points(client, "large_collection", points, batch_size=100)
```

### Оптимизация поиска

```python
# Оптимизация параметров поиска
search_result = client.query_points(
    collection_name="optimized_collection",
    query=np.random.rand(384).tolist(),
    limit=10,
    search_params=SearchParams(
        hnsw_ef=128,  # Параметр поиска HNSW
        exact=False   # Приблизительный поиск (не точный)
    )
)
```

## Мониторинг и диагностика

### Получение информации о коллекции

```python
# Получение информации о коллекции
collection_info = client.get_collection("text_collection")
print(f"Количество точек: {collection_info.points_count}")
print(f"Количество сегментов: {collection_info.segments_count}")
print(f"Статус: {collection_info.status}")

# Получение статистики производительности
telemetry = client.get_telemetry()
print("Телеметрия системы:")
print(telemetry)
```

### Анализ производительности

```python
import time

def benchmark_search(client, collection_name, query_vector, iterations=100):
    """Бенчмарк поиска"""
    start_time = time.time()
    
    for _ in range(iterations):
        client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=10
        )
    
    end_time = time.time()
    avg_time = (end_time - start_time) / iterations
    
    print(f"Среднее время поиска: {avg_time:.4f} секунд")
    print(f"Поисков в секунду: {1/avg_time:.2f}")

# Запуск бенчмарка
benchmark_search(client, "text_collection", np.random.rand(384).tolist())
```

## Резервное копирование и восстановление

### Создание снимков

```python
# Создание снимка коллекции
snapshot = client.create_snapshot(collection_name="text_collection")
print(f"Создан снимок: {snapshot.name}")

# Создание полного снимка системы
full_snapshot = client.create_full_snapshot()
print(f"Создан полный снимок: {full_snapshot.name}")

# Получение списка снимков
snapshots = client.list_snapshots(collection_name="text_collection")
for snapshot in snapshots:
    print(f"Снимок: {snapshot.name}, дата: {snapshot.creation_time}")
```

### Восстановление из снимка

```python
# Восстановление коллекции из снимка
client.delete_collection("restored_collection")
client.restore_snapshot(
    collection_name="restored_collection",
    snapshot_name="snapshot_2023-01-01"
)
```

## Практическое задание

1. Создайте коллекцию с оптимизированными параметрами HNSW
2. Реализуйте загрузку 1000 точек батчами по 50 элементов
3. Протестируйте производительность поиска с разными параметрами
4. Реализуйте скалярное квантование для коллекции
5. Проведите бенчмарк сравнения производительности до и после оптимизации

## Советы по оптимизации

1. **Размер батча**: Оптимальный размер батча зависит от размера векторов и доступной памяти (обычно 50-200)
2. **Параметры HNSW**: 
   - `m`: 16-64 для большинства случаев
   - `ef_construct`: 100-500
3. **Квантование**: Используйте для уменьшения использования памяти при допустимой потере точности
4. **Шардинг**: Используйте для коллекций > 1M точек
5. **Индексы**: Создавайте индексы для полей, по которым часто происходит фильтрация

## Распространенные проблемы производительности

1. **Медленный поиск**: Проверьте параметры HNSW и использование квантования
2. **Высокое потребление памяти**: Используйте квантование и оптимизируйте размер батча
3. **Медленная загрузка**: Увеличьте размер батча и используйте `wait=False`
4. **Проблемы с шардингом**: Проверьте равномерность распределения данных по шардам

## Заключение

В этом уроке мы рассмотрели оптимизацию производительности и масштабирование Qdrant. Мы изучили настройку индексов, квантование, шардинг и другие техники для повышения эффективности работы с векторными данными. В следующем уроке мы рассмотрим интеграцию Qdrant с другими системами и реальные кейсы использования.