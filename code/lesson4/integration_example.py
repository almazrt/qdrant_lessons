"""
Пример интеграции Qdrant и реальных кейсов использования
Урок 4: Интеграция Qdrant и реальные кейсы использования
"""

import numpy as np
import uuid
from datetime import datetime
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct


class DocumentationSearchEngine:
    def __init__(self, collection_name="documentation"):
        self.client = QdrantClient(":memory:")  # Для примера используем in-memory
        self.collection_name = collection_name
        
        # Создание коллекции если она не существует
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=384,
                    distance=Distance.COSINE
                )
            )
        print(f"Создана поисковая система документации с коллекцией '{collection_name}'")
    
    def index_documentation(self, docs):
        """Индексация документации"""
        print(f"Индексация {len(docs)} документов...")
        points = []
        for i, doc in enumerate(docs):
            # Для примера используем случайный вектор вместо реального эмбеддинга
            embedding = np.random.rand(384).tolist()
            
            point = PointStruct(
                id=i,
                vector=embedding,
                payload={
                    'title': doc['title'],
                    'content': doc['content'],
                    'section': doc.get('section', ''),
                    'url': doc.get('url', '')
                }
            )
            points.append(point)
        
        # Загрузка точек в коллекцию
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        print("Документация успешно проиндексирована")
    
    def search(self, query, limit=5):
        """Поиск по документации"""
        print(f"Поиск по запросу: '{query}'")
        # Для примера используем случайный вектор вместо реального эмбеддинга
        query_vector = np.random.rand(384).tolist()
        
        # Поиск похожих документов
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True
        )
        
        results = [
            {
                'title': hit.payload['title'],
                'content': hit.payload['content'],
                'url': hit.payload.get('url', ''),
                'score': hit.score
            }
            for hit in search_result.points
        ]
        
        return results


class ProductRecommendationSystem:
    def __init__(self, collection_name="products"):
        self.client = QdrantClient(":memory:")  # Для примера используем in-memory
        self.collection_name = collection_name
        
        # Создание коллекции для продуктов
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=128,  # Размерность вектора признаков продукта
                distance=Distance.COSINE
            )
        )
        print(f"Создана рекомендательная система с коллекцией '{collection_name}'")
    
    def add_products(self, products):
        """Добавление продуктов в систему"""
        print(f"Добавление {len(products)} продуктов...")
        points = []
        for product in products:
            point = PointStruct(
                id=product['id'],
                vector=product['features'],  # Вектор признаков продукта
                payload={
                    'name': product['name'],
                    'price': product['price'],
                    'category': product['category'],
                    'brand': product['brand'],
                    'description': product['description']
                }
            )
            points.append(point)
        
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        print("Продукты успешно добавлены")
    
    def recommend_products(self, user_preferences, user_history=None, limit=5):
        """Рекомендация продуктов на основе предпочтений пользователя"""
        print("Генерация рекомендаций...")
        # Комбинируем предпочтения пользователя в вектор
        preference_vector = self._combine_preferences(user_preferences, user_history)
        
        # Поиск похожих продуктов
        recommendations = self.client.query_points(
            collection_name=self.collection_name,
            query=preference_vector,
            limit=limit,
            with_payload=True
        )
        
        results = [
            {
                'id': hit.id,
                'name': hit.payload['name'],
                'price': hit.payload['price'],
                'category': hit.payload['category'],
                'score': hit.score
            }
            for hit in recommendations.points
        ]
        
        return results
    
    def _combine_preferences(self, user_preferences, user_history):
        """Комбинирование предпочтений пользователя в вектор"""
        # Это упрощенная реализация
        # В реальной системе здесь будет сложная логика
        # комбинирования предпочтений и истории просмотров
        return user_preferences  # Для примера просто возвращаем предпочтения


class ChatbotWithMemory:
    def __init__(self, collection_name="chat_memory"):
        self.client = QdrantClient(":memory:")
        self.collection_name = collection_name
        self.conversation_id = str(uuid.uuid4())
        
        # Создание коллекции для хранения памяти чат-бота
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=384,  # Размерность эмбеддингов
                distance=Distance.COSINE
            )
        )
        print(f"Создан чат-бот с памятью, ID разговора: {self.conversation_id}")
    
    def store_message(self, role, content, timestamp=None):
        """Сохранение сообщения в памяти"""
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        # Здесь должен быть код для генерации эмбеддинга контента
        # Для примера используем случайный вектор
        embedding = np.random.rand(384).tolist()
        
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                'role': role,  # 'user' или 'assistant'
                'content': content,
                'timestamp': timestamp,
                'conversation_id': self.conversation_id
            }
        )
        
        self.client.upsert(
            collection_name=self.collection_name,
            points=[point]
        )
        print(f"Сохранено сообщение от {role}: {content[:50]}...")
    
    def retrieve_context(self, query, limit=5):
        """Получение контекста для ответа"""
        # Генерация эмбеддинга для запроса
        query_vector = np.random.rand(384).tolist()  # В реальной системе генерируется из query
        
        # Поиск релевантных сообщений
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True
        )
        
        # Сортировка по времени
        context_messages = sorted(
            [
                {
                    'role': hit.payload['role'],
                    'content': hit.payload['content'],
                    'timestamp': hit.payload['timestamp']
                }
                for hit in search_result.points
            ],
            key=lambda x: x['timestamp']
        )
        
        return context_messages
    
    def generate_response(self, user_message):
        """Генерация ответа с учетом контекста"""
        print(f"Получено сообщение пользователя: {user_message}")
        # Сохраняем сообщение пользователя
        self.store_message('user', user_message)
        
        # Получаем контекст
        context = self.retrieve_context(user_message)
        
        # Здесь должен быть код для генерации ответа
        # с использованием языковой модели и контекста
        # Для примера возвращаем простой ответ
        response = f"Я получил ваше сообщение: '{user_message}'. Контекст беседы содержит {len(context)} сообщений."
        
        # Сохраняем ответ ассистента
        self.store_message('assistant', response)
        
        return response


def demonstrate_documentation_search():
    """Демонстрация поисковой системы документации"""
    print("\n=== ДЕМОНСТРАЦИЯ ПОИСКОВОЙ СИСТЕМЫ ДОКУМЕНТАЦИИ ===")
    
    # Создание поисковой системы
    search_engine = DocumentationSearchEngine()
    
    # Документы для индексации
    docs = [
        {
            'title': 'Установка Qdrant',
            'content': 'Qdrant можно установить через Docker или скачать бинарные файлы.',
            'section': 'installation',
            'url': 'https://qdrant.tech/documentation/installation/'
        },
        {
            'title': 'Создание коллекции',
            'content': 'Коллекции создаются с помощью метода create_collection.',
            'section': 'collections',
            'url': 'https://qdrant.tech/documentation/collections/'
        },
        {
            'title': 'Векторные индексы',
            'content': 'Qdrant поддерживает различные типы векторных индексов для оптимизации поиска.',
            'section': 'indexes',
            'url': 'https://qdrant.tech/documentation/indexes/'
        }
    ]
    
    # Индексация документов
    search_engine.index_documentation(docs)
    
    # Поиск
    results = search_engine.search("Как установить Qdrant?")
    print("\nРезультаты поиска:")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']} (Score: {result['score']:.4f})")
        print(f"   {result['content']}")
        print(f"   URL: {result['url']}\n")


def demonstrate_recommendation_system():
    """Демонстрация рекомендательной системы"""
    print("\n=== ДЕМОНСТРАЦИЯ РЕКОМЕНДАТЕЛЬНОЙ СИСТЕМЫ ===")
    
    # Создание рекомендательной системы
    rec_system = ProductRecommendationSystem()
    
    # Продукты
    products = [
        {
            'id': 1,
            'name': 'Смартфон XYZ',
            'price': 599.99,
            'category': 'electronics',
            'brand': 'TechCorp',
            'description': 'Последний смартфон с отличной камерой',
            'features': [0.8, 0.7, 0.9, 0.6] * 32  # Вектор признаков (128 элементов)
        },
        {
            'id': 2,
            'name': 'Ноутбук ABC',
            'price': 1299.99,
            'category': 'electronics',
            'brand': 'CompTech',
            'description': 'Мощный ноутбук для работы и игр',
            'features': [0.9, 0.8, 0.7, 0.5] * 32
        },
        {
            'id': 3,
            'name': 'Наушники DEF',
            'price': 199.99,
            'category': 'audio',
            'brand': 'SoundMax',
            'description': 'Беспроводные наушники с шумоподавлением',
            'features': [0.7, 0.6, 0.8, 0.9] * 32
        }
    ]
    
    # Добавление продуктов
    rec_system.add_products(products)
    
    # Предпочтения пользователя (вектор)
    user_preferences = [0.85, 0.75, 0.8, 0.55] * 32  # 128 элементов
    
    # Получение рекомендаций
    recommendations = rec_system.recommend_products(user_preferences)
    print("\nРекомендации:")
    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. {rec['name']} (${rec['price']}) - Score: {rec['score']:.4f}")


def demonstrate_chatbot():
    """Демонстрация чат-бота с памятью"""
    print("\n=== ДЕМОНСТРАЦИЯ ЧАТ-БОТА С ПАМЯТЬЮ ===")
    
    # Создание чат-бота
    chatbot = ChatbotWithMemory()
    
    # Симуляция диалога
    print("\nСимуляция диалога:")
    response1 = chatbot.generate_response("Привет! Как дела?")
    print(f"Бот: {response1}")
    
    response2 = chatbot.generate_response("Расскажи мне о возможностях Qdrant")
    print(f"Бот: {response2}")
    
    response3 = chatbot.generate_response("Какие еще темы мы обсуждали?")
    print(f"Бот: {response3}")


def main():
    """Основная функция для демонстрации всех примеров"""
    print("ИНТЕГРАЦИЯ QDRANT И РЕАЛЬНЫЕ КЕЙСЫ ИСПОЛЬЗОВАНИЯ")
    print("=" * 50)
    
    # Демонстрация поисковой системы документации
    demonstrate_documentation_search()
    
    # Демонстрация рекомендательной системы
    demonstrate_recommendation_system()
    
    # Демонстрация чат-бота с памятью
    demonstrate_chatbot()
    
    print("\nВсе примеры успешно выполнены!")


if __name__ == "__main__":
    main()