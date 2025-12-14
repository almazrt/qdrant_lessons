# Урок 4: Интеграция Qdrant и реальные кейсы использования

## Интеграция с фреймворками машинного обучения

### Интеграция с LangChain

LangChain - популярный фреймворк для создания приложений на основе языковых моделей. Qdrant может использоваться как векторная база данных для хранения и поиска эмбеддингов.

```python
from langchain.vectorstores import Qdrant
from langchain.embeddings import HuggingFaceEmbeddings

# Инициализация эмбеддингов
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Создание векторного хранилища Qdrant
qdrant = Qdrant.from_documents(
    documents=your_documents,
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="langchain_collection",
)

# Поиск похожих документов
docs = qdrant.similarity_search("ваш поисковый запрос", k=3)
```

### Интеграция с LlamaIndex

LlamaIndex (ранее GPT Index) также поддерживает Qdrant как векторное хранилище.

```python
from llama_index import VectorStoreIndex, SimpleDirectoryReader
from llama_index.vector_stores import QdrantVectorStore
from llama_index.storage.storage_context import StorageContext

# Загрузка документов
documents = SimpleDirectoryReader('data').load_data()

# Создание векторного хранилища Qdrant
vector_store = QdrantVectorStore(
    collection_name="llama_index_collection",
    host="localhost",
    port=6333
)

storage_context = StorageContext.from_defaults(vector_store=vector_store)

# Создание индекса
index = VectorStoreIndex.from_documents(
    documents, 
    storage_context=storage_context
)

# Создание движка запросов
query_engine = index.as_query_engine()

# Выполнение запроса
response = query_engine.query("Ваш вопрос здесь")
```

## Реальные кейсы использования

### Семантический поиск по документации

```python
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from sentence_transformers import SentenceTransformer

class DocumentationSearchEngine:
    def __init__(self, collection_name="documentation"):
        self.client = QdrantClient("localhost", port=6333)
        self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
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
    
    def index_documentation(self, docs):
        """Индексация документации"""
        points = []
        for i, doc in enumerate(docs):
            # Генерация эмбеддинга
            embedding = self.model.encode(doc['content']).tolist()
            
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
    
    def search(self, query, limit=5):
        """Поиск по документации"""
        # Генерация эмбеддинга для запроса
        query_vector = self.model.encode(query).tolist()
        
        # Поиск похожих документов
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True
        )
        
        return [
            {
                'title': hit.payload['title'],
                'content': hit.payload['content'],
                'url': hit.payload.get('url', ''),
                'score': hit.score
            }
            for hit in search_result.points
        ]

# Пример использования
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
    }
]

search_engine = DocumentationSearchEngine()
search_engine.index_documentation(docs)
results = search_engine.search("Как установить Qdrant?")
```

### Рекомендательная система для электронной коммерции

```python
import json
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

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
    
    def add_products(self, products):
        """Добавление продуктов в систему"""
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
    
    def recommend_products(self, user_preferences, user_history=None, limit=5):
        """Рекомендация продуктов на основе предпочтений пользователя"""
        # Комбинируем предпочтения пользователя в вектор
        preference_vector = self._combine_preferences(user_preferences, user_history)
        
        # Поиск похожих продуктов
        recommendations = self.client.query_points(
            collection_name=self.collection_name,
            query=preference_vector,
            limit=limit,
            with_payload=True
        )
        
        return [
            {
                'id': hit.id,
                'name': hit.payload['name'],
                'price': hit.payload['price'],
                'category': hit.payload['category'],
                'score': hit.score
            }
            for hit in recommendations.points
        ]
    
    def _combine_preferences(self, user_preferences, user_history):
        """Комбинирование предпочтений пользователя в вектор"""
        # Это упрощенная реализация
        # В реальной системе здесь будет сложная логика
        # комбинирования предпочтений и истории просмотров
        return user_preferences  # Для примера просто возвращаем предпочтения

# Пример использования
products = [
    {
        'id': 1,
        'name': 'Смартфон XYZ',
        'price': 599.99,
        'category': 'electronics',
        'brand': 'TechCorp',
        'description': 'Последний смартфон с отличной камерой',
        'features': [0.8, 0.7, 0.9, 0.6]  # Вектор признаков
    },
    {
        'id': 2,
        'name': 'Ноутбук ABC',
        'price': 1299.99,
        'category': 'electronics',
        'brand': 'CompTech',
        'description': 'Мощный ноутбук для работы и игр',
        'features': [0.9, 0.8, 0.7, 0.5]
    }
]

rec_system = ProductRecommendationSystem()
rec_system.add_products(products)

# Предпочтения пользователя (вектор)
user_preferences = [0.85, 0.75, 0.8, 0.55]

recommendations = rec_system.recommend_products(user_preferences)
print("Рекомендации:")
for rec in recommendations:
    print(f"- {rec['name']} (${rec['price']}) - Score: {rec['score']:.4f}")
```

### Чат-бот с контекстной памятью

```python
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
import uuid
from datetime import datetime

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
    
    def store_message(self, role, content, timestamp=None):
        """Сохранение сообщения в памяти"""
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        # Здесь должен быть код для генерации эмбеддинга контента
        # Для примера используем случайный вектор
        import numpy as np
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
    
    def retrieve_context(self, query, limit=5):
        """Получение контекста для ответа"""
        # Генерация эмбеддинга для запроса
        import numpy as np
        query_vector = np.random.rand(384).tolist()  # В реальной системе генерируется из query
        
        # Поиск релевантных сообщений
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
            query_filter={
                'must': [
                    {
                        'key': 'conversation_id',
                        'match': {
                            'value': self.conversation_id
                        }
                    }
                ]
            }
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

# Пример использования
chatbot = ChatbotWithMemory()

# Симуляция диалога
response1 = chatbot.generate_response("Привет! Как дела?")
print(f"Бот: {response1}")

response2 = chatbot.generate_response("Расскажи мне о возможностях Qdrant")
print(f"Бот: {response2}")

response3 = chatbot.generate_response("Какие еще темы мы обсуждали?")
print(f"Бот: {response3}")
```

## Практическое задание

1. Создайте приложение для семантического поиска по набору документов
2. Реализуйте рекомендательную систему для любого типа товаров
3. Разработайте чат-бота с контекстной памятью
4. Интегрируйте одну из систем с внешним фреймворком (LangChain или LlamaIndex)

## Советы по интеграции

1. **Выбор модели эмбеддинга**: Используйте модели, подходящие для вашего домена
2. **Обработка ошибок**: Всегда реализуйте надежную обработку ошибок при работе с внешними сервисами
3. **Кэширование**: Кэшируйте эмбеддинги для часто используемых данных
4. **Мониторинг**: Реализуйте мониторинг производительности и логирование

## Распространенные проблемы интеграции

1. **Несовместимость версий**: Убедитесь, что версии библиотек совместимы
2. **Проблемы с сетью**: Обрабатывайте сетевые ошибки и таймауты
3. **Ограничения по памяти**: Оптимизируйте использование памяти при работе с большими объемами данных
4. **Производительность**: Используйте батчевую обработку и асинхронные вызовы

## Заключение

В этом уроке мы рассмотрели интеграцию Qdrant с популярными фреймворками и реальные кейсы использования. Мы изучили создание систем семантического поиска, рекомендательных систем и чат-ботов с контекстной памятью. Эти примеры демонстрируют мощь и гибкость Qdrant для решения различных задач искусственного интеллекта.