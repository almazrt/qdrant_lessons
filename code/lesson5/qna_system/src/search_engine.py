import numpy as np

class SearchEngine:
    def __init__(self, client, collection_name="documents"):
        self.client = client
        self.collection_name = collection_name
        # В реальной системе здесь будет загрузка модели для генерации эмбеддингов
        print(f"Поисковая система инициализирована с коллекцией '{collection_name}'")
    
    def generate_embedding(self, text):
        """Генерация эмбеддинга для текста"""
        # В реальной системе здесь будет код для генерации реального эмбеддинга
        # Для примера используем случайный вектор
        return np.random.rand(384).tolist()
    
    def search(self, query, limit=5):
        """Поиск релевантных документов"""
        print(f"Поиск по запросу: '{query}'")
        query_vector = self.generate_embedding(query)
        
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True
        )
        
        results = [
            {
                'id': hit.id,
                'title': hit.payload.get('title', ''),
                'content': hit.payload['content'],
                'source': hit.payload.get('source', ''),
                'score': hit.score
            }
            for hit in search_result.points
        ]
        
        return results