import json
import os
import sys

# Добавляем путь к директории src в sys.path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from qdrant_client import QdrantClient
from indexer import DocumentIndexer
from qna_system import QnASystem

def load_sample_data():
    """Загрузка примера данных"""
    # Получаем путь к файлу документов
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_file = os.path.join(current_dir, 'data', 'documents.json')
    
    print(f"Загрузка данных из {data_file}...")
    with open(data_file, 'r', encoding='utf-8') as f:
        sample_documents = json.load(f)
    
    print(f"Загружено {len(sample_documents)} документов")
    return sample_documents

def main():
    """Главная функция приложения"""
    print("СИСТЕМА ВОПРОСОВ И ОТВЕТОВ НА БАЗЕ QDRANT")
    print("=" * 50)
    
    # Создание общего клиента Qdrant
    client = QdrantClient(":memory:")
    
    # Загрузка примера данных
    documents = load_sample_data()
    
    # Индексация документов
    print("\nИндексация документов...")
    indexer = DocumentIndexer(client)
    indexed_count = indexer.index_documents(documents)
    print(f"Проиндексировано {indexed_count} документов")
    
    # Создание системы вопросов и ответов
    qna_system = QnASystem(client)
    
    # Демонстрационные вопросы
    demo_questions = [
        "Что такое Qdrant?",
        "Как создать коллекцию в Qdrant?",
        "Как работает поиск в Qdrant?",
        "Какие индексы использует Qdrant?",
        "Как масштабировать Qdrant?"
    ]
    
    print("\nДЕМОНСТРАЦИЯ РАБОТЫ СИСТЕМЫ")
    print("-" * 30)
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n{i}. Вопрос: {question}")
        result = qna_system.answer_question(question)
        print(f"Ответ: {result['answer']}")
        print("Источники:")
        for j, source in enumerate(result['sources'], 1):
            print(f"  {j}. {source['title']} (Релевантность: {source['score']:.4f})")
    
    print("\n" + "=" * 50)
    print("Демонстрация завершена!")

if __name__ == "__main__":
    main()