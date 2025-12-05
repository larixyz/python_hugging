# RAG Simples e Rápido 🚀

Exemplo **minimalista** de RAG (Retrieval-Augmented Generation) usando Python e Hugging Face.

## O que é RAG?

RAG busca documentos relevantes em uma base de conhecimento usando embeddings semânticos. Simples e rápido!

## Funcionalidades

- ✅ Vetorização com `sentence-transformers` (modelo ultra-leve)
- ✅ Busca por similaridade de cosseno
- ✅ Código simples e direto (~50 linhas)
- ✅ Execução rápida (~0.1s por busca)

## Instalação

```bash
pip install -r requirements.txt
```

## Como Usar

Execute o exemplo:

```bash
python rag_example.py
```

**Saída esperada:**
```
Carregando modelo...
✓ 5 documentos indexados

============================================================
🚀 RAG SIMPLES E RÁPIDO
============================================================

❓ O que é Python?
📄 Contexto encontrado:
  1. Python é uma linguagem de programação interpretada e de alto nível.
  2. Machine Learning é aprendizado automático a partir de dados.
```

### Usando em seu próprio código

```python
from rag_example import SimpleRAG

# Inicializa
rag = SimpleRAG()

# Adiciona documentos
docs = [
    "Seu documento 1",
    "Seu documento 2",
]
rag.add_documents(docs)

# Busca
resultados = rag.query("Sua pergunta?")
```

## Como Funciona

1. **Embeddings**: Textos convertidos em vetores usando `paraphrase-MiniLM-L3-v2` (~60MB)
2. **Busca**: Similaridade de cosseno para encontrar documentos relevantes
3. **Resultado**: Retorna os 2 documentos mais similares

## Modelo Utilizado

- **paraphrase-MiniLM-L3-v2**: Modelo ultra-leve e rápido (2x mais rápido que MiniLM-L6)

## Requisitos

- Python 3.8+
- Apenas 2 dependências: `sentence-transformers` e `numpy`
- ~60MB de espaço para o modelo

## Por que é rápido?

- ✅ Modelo ultra-leve (60MB vs 300MB)
- ✅ Sem FAISS (busca direta é mais simples)
- ✅ Sem geração de texto (foco em retrieval)
- ✅ Poucos documentos = indexação instantânea

## Próximos Passos

Para um RAG mais completo, adicione:
- Geração de texto com FLAN-T5 ou GPT
- Suporte para documentos PDF/TXT
- Chunking de textos longos
- Persistência do índice

---

**Exemplo educacional - use livremente!** 🎓
