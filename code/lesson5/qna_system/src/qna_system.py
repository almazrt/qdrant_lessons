import sys
import os

# Добавляем путь к директории src в sys.path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from search_engine import SearchEngine

class QnASystem:
    def __init__(self, client):
        self.search_engine = SearchEngine(client)
        # В реальной системе здесь будет загрузка языковой модели
        print("Система вопросов и ответов инициализирована")
    
    def answer_question(self, question):
        """Генерация ответа на вопрос"""
        print(f"Генерация ответа на вопрос: '{question}'")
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