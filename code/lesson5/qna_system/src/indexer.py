import json
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

class DocumentIndexer:
    def __init__(self, client, collection_name="documents"):
        self.client = client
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
        print(f"Индексатор документов инициализирован с коллекцией '{collection_name}'")
    
    def load_documents(self, file_path):
        """Загрузка документов из файла"""
        print(f"Загрузка документов из {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        print(f"Загружено {len(documents)} документов")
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
        print(f"Генерация эмбеддингов для {len(texts)} текстов...")
        embeddings = [np.random.rand(384).tolist() for _ in texts]
        return embeddings
    
    def index_documents(self, documents):
        """Индексация документов в Qdrant"""
        print("Индексация документов в Qdrant...")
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
        
        print(f"Успешно проиндексировано {len(points)} документов")
        return len(points)