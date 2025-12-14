"""
Пример работы с эмбеддингами и продвинутыми функциями Qdrant
Урок 2: Работа с эмбеддингами и продвинутые функции Qdrant
"""

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue, Range


def main():
    # Подключение к in-memory экземпляру Qdrant
    client = QdrantClient(":memory:")
    
    # Создание коллекции с параметрами для текстовых эмбеддингов
    print("Создание коллекции для текстовых данных...")
    client.create_collection(
        collection_name="text_collection",
        vectors_config=VectorParams(
            size=384,  # Размерность эмбеддингов от MiniLM
            distance=Distance.COSINE  # Косинусное расстояние для текста
        )
    )
    
    # Текстовые документы для индексации
    documents = [
        {
            "text": "Qdrant - это векторная база данных для поиска схожих объектов.",
            "category": "technology",
            "author": "John Doe"
        },
        {
            "text": "Python - популярный язык программирования для машинного обучения.",
            "category": "programming",
            "author": "Jane Smith"
        },
        {
            "text": "Машинное обучение позволяет компьютерам учиться без явного программирования.",
            "category": "AI",
            "author": "Alice Johnson"
        },
        {
            "text": "Векторные базы данных эффективны для хранения и поиска эмбеддингов.",
            "category": "technology",
            "author": "Bob Wilson"
        },
        {
            "text": "Нейронные сети состоят из множества взаимосвязанных нейронов.",
            "category": "AI",
            "author": "Charlie Brown"
        }
    ]
    
    # Для примера используем случайные векторы вместо реальных эмбеддингов
    print("Генерация случайных эмбеддингов...")
    np.random.seed(42)
    embeddings = [np.random.rand(384).tolist() for _ in documents]
    
    # Создание точек для коллекции
    print("Создание точек для коллекции...")
    points = [
        PointStruct(
            id=idx,
            vector=embedding,
            payload={**document, "id": idx}  # Добавляем id в payload
        )
        for idx, (document, embedding) in enumerate(zip(documents, embeddings))
    ]
    
    # Загрузка точек в коллекцию
    print("Загрузка точек в коллекцию...")
    operation_info = client.upsert(
        collection_name="text_collection",
        wait=True,
        points=points
    )
    
    print(f"Результат загрузки: {operation_info}")
    
    # Семантический поиск
    print("\nСемантический поиск...")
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
        print(f"Author: {hit.payload['author']}")
        print("---")
    
    # Расширенная фильтрация
    print("\nФильтрованный поиск по категории 'technology'...")
    category_filter = Filter(
        must=[
            FieldCondition(
                key="category",
                match=MatchValue(value="technology")
            )
        ]
    )
    
    filtered_results = client.query_points(
        collection_name="text_collection",
        query=query_embedding,
        query_filter=category_filter,
        limit=5,
        with_payload=True
    )
    
    print("Результаты фильтрованного поиска:")
    for hit in filtered_results.points:
        print(f"Score: {hit.score:.4f}")
        print(f"Text: {hit.payload['text']}")
        print(f"Category: {hit.payload['category']}")
        print("---")
    
    # Создание коллекции с несколькими векторами
    print("\nСоздание коллекции с несколькими векторами...")
    client.create_collection(
        collection_name="multi_vector_collection",
        vectors_config={
            "text": VectorParams(size=384, distance=Distance.COSINE),
            "image": VectorParams(size=512, distance=Distance.COSINE)
        }
    )
    
    # Добавление точек с несколькими векторами
    print("Добавление точек с несколькими векторами...")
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
    
    print("Пример завершен успешно!")


if __name__ == "__main__":
    main()