"""
Exemplo SIMPLES e RÁPIDO de RAG usando Hugging Face
Busca documentos relevantes usando embeddings e retorna contexto
"""

from sentence_transformers import SentenceTransformer
import numpy as np

class SimpleRAG:
    def __init__(self):
        print("Carregando modelo...")
        # Modelo leve e rápido para embeddings
        self.model = SentenceTransformer('paraphrase-MiniLM-L3-v2')  # Mais rápido!
        self.documents = []
        self.embeddings = None
        
    def add_documents(self, documents):
        """Adiciona documentos"""
        self.documents = documents
        self.embeddings = self.model.encode(documents, show_progress_bar=False)
        print(f"✓ {len(documents)} documentos indexados")
        
    def search(self, query, top_k=2):
        """Busca documentos relevantes"""
        # Vetoriza a pergunta
        query_emb = self.model.encode([query], show_progress_bar=False)[0]
        
        # Calcula similaridade com todos os documentos (cosine similarity)
        similarities = np.dot(self.embeddings, query_emb) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_emb)
        )
        
        # Pega os top_k mais similares
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [self.documents[i] for i in top_indices]
        
    def query(self, question):
        """Busca e retorna contexto relevante"""
        results = self.search(question)
        print(f"\n❓ {question}")
        print("📄 Contexto encontrado:")
        for i, doc in enumerate(results, 1):
            print(f"  {i}. {doc}")
        return results


def main():
    # Base de conhecimento
    docs = [
        "Python é uma linguagem de programação interpretada e de alto nível.",
        "Hugging Face oferece modelos de IA pré-treinados gratuitamente.",
        "RAG combina busca de documentos com geração de texto.",
        "Machine Learning é aprendizado automático a partir de dados.",
        "Transformers usam mecanismo de atenção para processar texto.",
    ]
    
    # Configura RAG
    rag = SimpleRAG()
    rag.add_documents(docs)
    
    # Testa buscas
    print("\n" + "="*60)
    print("🚀 RAG SIMPLES E RÁPIDO")
    print("="*60)
    
    rag.query("O que é Python?")
    rag.query("O que faz o Hugging Face?")
    

if __name__ == "__main__":
    main()
