"""
Базовый пример работы с Qdrant
Урок 1: Введение в Qdrant и основы векторных баз данных
"""

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue, PointIdsList


def main():
    # Подключение к in-memory экземпляру Qdrant (для тестирования)
    client = QdrantClient(":memory:")
    
    # Создание коллекции с параметрами векторов
    print("Создание коллекции...")
    client.create_collection(
        collection_name="test_collection",
        vectors_config=VectorParams(size=4, distance=Distance.DOT)
    )
    
    # Добавление нескольких точек
    print("Добавление точек...")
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

    print(f"Результат добавления точек: {operation_info}")
    
    # Поиск ближайших соседей
    print("\nПоиск ближайших соседей...")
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
        
    # Поиск с фильтром по стране
    print("\nФильтрованный поиск по стране Germany...")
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
        
    # Обновление полезной нагрузки точки
    print("\nОбновление полезной нагрузки...")
    client.set_payload(
        collection_name="test_collection",
        payload={
            "visited": True
        },
        points=[1, 2]
    )
    
    # Проверка обновления
    print("Проверка обновленных точек...")
    retrieved_points = client.retrieve(
        collection_name="test_collection",
        ids=[1, 2]
    )
    
    for point in retrieved_points:
        print(f"ID: {point.id}, Payload: {point.payload}")
        
    # Удаление точек
    print("\nУдаление точек...")
    client.delete(
        collection_name="test_collection",
        points_selector=PointIdsList(points=[3])
    )
    
    # Проверка удаления
    print("Проверка после удаления...")
    search_result = client.query_points(
        collection_name="test_collection",
        query=[0.2, 0.1, 0.9, 0.7],
        limit=10
    )
    
    print("Все оставшиеся точки:")
    for hit in search_result.points:
        print(f"ID: {hit.id}, Score: {hit.score}")
        print(f"Payload: {hit.payload}")
        print("---")
    
    print("\nПример завершен успешно!")


if __name__ == "__main__":
    main()