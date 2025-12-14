"""
Пример оптимизации производительности и масштабирования Qdrant
Урок 3: Оптимизация производительности и масштабирование Qdrant
"""

import time
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct, 
    HnswConfigDiff, ScalarQuantization, 
    ScalarQuantizationConfig, ScalarType,
    SearchParams
)


def create_optimized_collection(client):
    """Создание оптимизированной коллекции"""
    print("Создание оптимизированной коллекции...")
    
    # Настройка параметров HNSW
    hnsw_config = HnswConfigDiff(
        m=16,              # Количество соседей в графе
        ef_construct=100,  # Размер поиска при построении графа
        full_scan_threshold=10000  # Порог для перехода к полному сканированию
    )
    
    # Создание коллекции со скалярным квантованием
    client.create_collection(
        collection_name="optimized_collection",
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        hnsw_config=hnsw_config,
        quantization_config=ScalarQuantization(
            scalar=ScalarQuantizationConfig(
                type=ScalarType.INT8,
                quantile=0.99,
                always_ram=True
            )
        )
    )
    
    print("Оптимизированная коллекция создана")


def batch_upload_points(client, collection_name, points, batch_size=100):
    """Загрузка точек батчами для оптимальной производительности"""
    print(f"Загрузка {len(points)} точек батчами по {batch_size}...")
    
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(
            collection_name=collection_name,
            points=batch,
            wait=False  # Не ждать завершения операции
        )
        print(f"Загружено {min(i + batch_size, len(points))}/{len(points)} точек")


def benchmark_search(client, collection_name, query_vector, iterations=10):
    """Бенчмарк поиска"""
    print(f"Запуск бенчмарка поиска ({iterations} итераций)...")
    
    start_time = time.time()
    
    for _ in range(iterations):
        client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=10
        )
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / iterations
    
    print(f"Общее время: {total_time:.4f} секунд")
    print(f"Среднее время поиска: {avg_time:.4f} секунд")
    print(f"Поисков в секунду: {1/avg_time:.2f}")
    
    return avg_time


def main():
    # Подключение к in-memory экземпляру Qdrant
    client = QdrantClient(":memory:")
    
    # Создание оптимизированной коллекции
    create_optimized_collection(client)
    
    # Генерация точек для тестирования
    print("\nГенерация тестовых данных...")
    documents = [f"Документ {i}" for i in range(1000)]
    embeddings = [np.random.rand(384).tolist() for _ in documents]
    
    points = [
        PointStruct(
            id=i,
            vector=embedding,
            payload={"text": doc, "id": i}
        )
        for i, (doc, embedding) in enumerate(zip(documents, embeddings))
    ]
    
    # Загрузка точек с оптимизацией
    batch_upload_points(client, "optimized_collection", points, batch_size=100)
    
    # Получение информации о коллекции
    print("\nПолучение информации о коллекции...")
    collection_info = client.get_collection("optimized_collection")
    print(f"Количество точек: {collection_info.points_count}")
    print(f"Количество сегментов: {collection_info.segments_count}")
    print(f"Статус: {collection_info.status}")
    
    # Бенчмарк поиска
    print("\n--- Бенчмарк поиска ---")
    query_vector = np.random.rand(384).tolist()
    avg_time = benchmark_search(client, "optimized_collection", query_vector, iterations=10)
    
    # Поиск с оптимизированными параметрами
    print("\n--- Поиск с оптимизированными параметрами ---")
    start_time = time.time()
    
    search_result = client.query_points(
        collection_name="optimized_collection",
        query=query_vector,
        limit=10,
        search_params=SearchParams(
            hnsw_ef=128,  # Параметр поиска HNSW
            exact=False   # Приблизительный поиск (не точный)
        )
    )
    
    end_time = time.time()
    optimized_time = end_time - start_time
    
    print(f"Время оптимизированного поиска: {optimized_time:.4f} секунд")
    print(f"Улучшение производительности: {((avg_time - optimized_time) / avg_time * 100):.2f}%")
    print(f"Найдено результатов: {len(search_result.points)}")
    
    # Демонстрация работы с шардами (в in-memory режиме ограничена)
    print("\n--- Информация о шардах ---")
    try:
        shard_info = client.collection_cluster_info("optimized_collection")
        print("Информация о кластеризации получена")
    except Exception as e:
        print(f"Информация о кластеризации недоступна в in-memory режиме: {e}")
    
    print("\nПример завершен успешно!")


if __name__ == "__main__":
    main()