import torch
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# --- BASE DE CONHECIMENTO ---
knowledge_base = [
    "O planeta Xylos-9 foi descoberto em 2140 pela exploradora Dra. Helena Vance.",
    "Xylos-9 possui uma atmosfera rica em gás neon, o que dá ao céu uma cor roxa brilhante.",
    "A principal fonte de alimento em Xylos-9 são os cristais de energia que crescem no subsolo.",
    "A gravidade em Xylos-9 é metade da gravidade da Terra, permitindo saltos enormes."
]

print("Carregando modelos...")
# MODELOS ATUALIZADOS
embedder = SentenceTransformer('all-mpnet-base-v2')
generator = pipeline("text2text-generation", model="google/flan-t5-large")

# --- EMBEDDINGS E INDEXAÇÃO ---
print("Criando embeddings...")
corpus_embeddings = embedder.encode(knowledge_base, convert_to_numpy=True)
faiss.normalize_L2(corpus_embeddings)

dimension = corpus_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(corpus_embeddings)

# --- FUNÇÃO RAG MELHORADA ---
def rag_chat(pergunta, k=3):
    print(f"\n--- Pergunta: {pergunta}")

    # embedding da pergunta
    pergunta_embedding = embedder.encode([pergunta], convert_to_numpy=True)
    faiss.normalize_L2(pergunta_embedding)

    # top-k busca inicial
    distances, indices = index.search(pergunta_embedding, k)
    distances = distances[0]
    indices = indices[0]

    print("Raw distances:", distances)
    print("Raw indices:", indices)

    # cria pares (index, distance) válidos
    scored = [(int(idx), float(score)) 
              for idx, score in zip(indices, distances) 
              if idx != -1]

    if not scored:
        print("Nenhum contexto recuperado.")
        return "I don't know based on the context."

    # ordena por maior similaridade
    scored = sorted(scored, key=lambda x: x[1], reverse=True)
    print("Top scored:", scored)

    # extrai contextos únicos
    seen = set()
    top_texts = []
    for idx, score in scored:
        if idx not in seen:
            seen.add(idx)
            top_texts.append((knowledge_base[idx], score))

    print("Top contexts (text, score):")
    for t, s in top_texts:
        print(f" - ({s:.4f}) {t}")

    # junta o contexto mais relevante
    combined_context = "\n".join([t for t, _ in top_texts])

    # prompt rígido para obrigar a usar apenas o contexto
    prompt = (
        "Answer the question using ONLY the information from the context. "
        "If the context is in another language, translate as needed. "
        "If the answer is not in the context, reply exactly: 'I don't know based on the context.'\n\n"
        f"Context:\n{combined_context}\n\n"
        f"Question: {pergunta}\nAnswer:"
    )

    resposta = generator(prompt, max_length=100, do_sample=False)[0]["generated_text"]
    print("Generated answer:", resposta)
    return resposta

# --- TESTES ---
print("\n=== Teste 1 ===")
print("Resposta:", rag_chat("What color is the sky on Xylos-9?"))

print("\n=== Teste 2 ===")
print("Resposta:", rag_chat("Who discovered Xylos-9?"))
