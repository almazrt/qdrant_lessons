# Урок 5: Полный проект - создание системы вопросов и ответов (Q&A)

## Обзор проекта

В этом заключительном уроке мы создадим полноценную систему вопросов и ответов, которая объединяет все изученные концепции. Система будет включать:

1. Индексацию документов
2. Генерацию эмбеддингов
3. Семантический поиск
4. Генерацию ответов с использованием языковой модели

## Архитектура системы

```
[Документы] → [Эмбеддинги] → [Qdrant] ←→ [Поиск] ← [Вопросы пользователя]
                                      ↓
                              [Языковая модель] → [Ответы]
```

## Реализация проекта

### Структура проекта

```
qna_system/
├── data/
│   ├── documents.json
│   └── qa_pairs.json
├── src/
│   ├── indexer.py
│   ├── search_engine.py
│   ├── qna_system.py
│   └── utils.py
├── models/
│   └── embeddings/
├── config/
│   └── settings.py
└── main.py
```

### Основные компоненты

#### 1. Индексатор документов

```python
# src/indexer.py
import json
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

class DocumentIndexer:
    def __init__(self, collection_name="documents", qdrant_host="localhost", qdrant_port=6333):
        self.client = QdrantClient(host=qdrant_host, port=qdrant_port)
        self.collection_name = collection_name
        
        # Создание коллекции если она не существует
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=384,  # Размерность эмбеддингов
                    distance=Distance.COSINE
                )
            )
    
    def load_documents(self, file_path):
        """Загрузка документов из файла"""
        with open(file_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        return documents
    
    def generate_embeddings(self, texts):
        """Генерация эмбеддингов для текстов"""
        # В реальной системе здесь будет код для генерации реальных эмбеддингов
        # Например, с использованием Sentence Transformers:
        #
        # from sentence_transformers import SentenceTransformer
        # model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        # embeddings = model.encode(texts)
        # return embeddings
        
        # Для примера используем случайные векторы
        return [np.random.rand(384).tolist() for _ in texts]
    
    def index_documents(self, documents):
        """Индексация документов в Qdrant"""
        texts = [doc['content'] for doc in documents]
        embeddings = self.generate_embeddings(texts)
        
        points = []
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            point = PointStruct(
                id=i,
                vector=embedding,
                payload={
                    'title': doc.get('title', ''),
                    'content': doc['content'],
                    'source': doc.get('source', ''),
                    'timestamp': doc.get('timestamp', '')
                }
            )
            points.append(point)
        
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        
        return len(points)
```

#### 2. Поисковая система

```python
# src/search_engine.py
import numpy as np
from qdrant_client import QdrantClient

class SearchEngine:
    def __init__(self, collection_name="documents", qdrant_host="localhost", qdrant_port=6333):
        self.client = QdrantClient(host=qdrant_host, port=qdrant_port)
        self.collection_name = collection_name
        # В реальной системе здесь будет загрузка модели для генерации эмбеддингов
    
    def generate_embedding(self, text):
        """Генерация эмбеддинга для текста"""
        # В реальной системе здесь будет код для генерации реального эмбеддинга
        # Для примера используем случайный вектор
        return np.random.rand(384).tolist()
    
    def search(self, query, limit=5):
        """Поиск релевантных документов"""
        query_vector = self.generate_embedding(query)
        
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True
        )
        
        return [
            {
                'id': hit.id,
                'title': hit.payload.get('title', ''),
                'content': hit.payload['content'],
                'source': hit.payload.get('source', ''),
                'score': hit.score
            }
            for hit in search_result.points
        ]
```

#### 3. Система вопросов и ответов

```python
# src/qna_system.py
from src.search_engine import SearchEngine

class QnASystem:
    def __init__(self):
        self.search_engine = SearchEngine()
        # В реальной системе здесь будет загрузка языковой модели
    
    def answer_question(self, question):
        """Генерация ответа на вопрос"""
        # Поиск релевантных документов
        relevant_docs = self.search_engine.search(question, limit=3)
        
        # Формирование контекста для генерации ответа
        context = "\n\n".join([
            f"Документ {i+1} (Релевантность: {doc['score']:.4f}):\n{doc['content']}"
            for i, doc in enumerate(relevant_docs)
        ])
        
        # В реальной системе здесь будет код для генерации ответа
        # с использованием языковой модели, например:
        #
        # prompt = f"Контекст:\n{context}\n\nВопрос: {question}\nОтвет:"
        # answer = language_model.generate(prompt)
        # return answer
        
        # Для примера возвращаем сгенерированный ответ
        answer = self._generate_sample_answer(question, context)
        return {
            'answer': answer,
            'sources': [
                {
                    'title': doc['title'],
                    'source': doc['source'],
                    'score': doc['score']
                }
                for doc in relevant_docs
            ]
        }
    
    def _generate_sample_answer(self, question, context):
        """Генерация примера ответа (в реальной системе будет использоваться языковая модель)"""
        return f"На основе предоставленных документов, ответ на ваш вопрос '{question}' следующий:\n\n{context[:200]}...\n\nПожалуйста, обратите внимание, что это демонстрационная система. В реальной системе здесь будет сгенерирован точный ответ с использованием языковой модели."
```

#### 4. Главный файл приложения

```python
# main.py
import json
from src.indexer import DocumentIndexer
from src.qna_system import QnASystem

def load_sample_data():
    """Загрузка примера данных"""
    sample_documents = [
        {
            "title": "Введение в Qdrant",
            "content": "Qdrant - это векторная база данных, разработанная для эффективного хранения и поиска векторных представлений данных. Она используется в различных приложениях искусственного интеллекта, таких как семантический поиск, рекомендательные системы и чат-боты.",
            "source": "official_docs",
            "timestamp": "2023-01-01"
        },
        {
            "title": "Создание коллекций в Qdrant",
            "content": "Коллекции в Qdrant создаются с помощью метода create_collection. Каждая коллекция имеет конфигурацию векторов, включающую размерность и метрику расстояния. Поддерживаются различные метрики: косинусное расстояние, евклидово расстояние, точечное произведение и другие.",
            "source": "official_docs",
            "timestamp": "2023-01-02"
        },
        {
            "title": "Поиск в Qdrant",
            "content": "Поиск в Qdrant осуществляется с помощью метода query_points. Он принимает вектор запроса и возвращает наиболее похожие векторы из коллекции. Можно использовать фильтры для ограничения поиска по метаданным документов.",
            "source": "official_docs",
            "timestamp": "2023-01-03"
        }
    ]
    
    return sample_documents

def main():
    """Главная функция приложения"""
    print("СИСТЕМА ВОПРОСОВ И ОТВЕТОВ НА БАЗЕ QDRANT")
    print("=" * 50)
    
    # Загрузка примера данных
    documents = load_sample_data()
    
    # Индексация документов
    print("Индексация документов...")
    indexer = DocumentIndexer()
    indexed_count = indexer.index_documents(documents)
    print(f"Проиндексировано {indexed_count} документов")
    
    # Создание системы вопросов и ответов
    qna_system = QnASystem()
    
    # Интерактивный режим
    print("\nСистема готова к работе!")
    print("Введите ваш вопрос или 'выход' для завершения")
    
    while True:
        question = input("\nВаш вопрос: ").strip()
        
        if question.lower() in ['выход', 'exit', 'quit']:
            print("Спасибо за использование системы!")
            break
        
        if not question:
            continue
        
        # Генерация ответа
        result = qna_system.answer_question(question)
        
        print(f"\nОтвет: {result['answer']}")
        print("\nИсточники:")
        for i, source in enumerate(result['sources'], 1):
            print(f"{i}. {source['title']} (Релевантность: {source['score']:.4f})")

if __name__ == "__main__":
    main()
```

## Запуск проекта

### 1. Установка зависимостей

```bash
# Создание виртуального окружения
python3 -m venv venv
source venv/bin/activate  # На Windows: venv\Scripts\activate

# Установка зависимостей
pip install qdrant-client numpy
# Для реальной системы также понадобятся:
# pip install sentence-transformers torch transformers
```

### 2. Запуск Qdrant

```bash
# Запуск Qdrant через Docker
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant
```

### 3. Запуск приложения

```bash
python main.py
```

## Практическое задание

1. Реализуйте полноценную систему вопросов и ответов по предложенному шаблону
2. Добавьте реальную генерацию эмбеддингов с использованием Sentence Transformers
3. Интегрируйте языковую модель для генерации ответов
4. Добавьте веб-интерфейс с использованием Flask или FastAPI
5. Реализуйте систему оценки качества ответов

## Советы по улучшению

1. **Кэширование эмбеддингов**: Сохраняйте эмбеддинги для часто используемых документов
2. **Пагинация результатов**: Реализуйте пагинацию для больших коллекций
3. **Логирование**: Добавьте подробное логирование для отладки и мониторинга
4. **Обработка ошибок**: Реализуйте надежную обработку ошибок во всех компонентах
5. **Тестирование**: Напишите unit-тесты для всех компонентов системы

## Расширение функциональности

1. **Многозначные вопросы**: Реализуйте обработку вопросов, требующих информации из нескольких документов
2. **Персонализация**: Добавьте персонализацию ответов на основе истории пользователя
3. **Обратная связь**: Реализуйте систему сбора обратной связи для улучшения качества ответов
4. **Мультиязычность**: Добавьте поддержку нескольких языков
5. **Аналитика**: Реализуйте аналитику по популярным вопросам и качеству ответов

## Заключение

Поздравляем! Вы завершили курс по Qdrant. Теперь вы знаете:

1. Основы векторных баз данных и Qdrant
2. Работу с эмбеддингами и продвинутыми функциями Qdrant
3. Оптимизацию производительности и масштабирование
4. Интеграцию с другими системами и реальные кейсы использования
5. Создание полноценных приложений на базе Qdrant

Qdrant - мощный инструмент для работы с векторными данными, который открывает широкие возможности для создания интеллектуальных приложений. Продолжайте экспериментировать и развивать свои навыки!