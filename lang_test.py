import numpy as np
import requests
import json
from embedding_utils import get_embedding

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def generate_response_with_ollama(query: str, context_sentences: list[str], llm_model: str = "gemma3n:e2b", ollama_url: str = "http://localhost:11434/api/generate"):
    context = "\n".join(context_sentences)
    prompt = f"根據以下提供的上下文來回答問題。如果答案不在上下文中，請說明你不知道。\n\n上下文:\n{context}\n\n問題: {query}\n答案:"

    payload = {
        "model": llm_model,
        "prompt": prompt,
        "stream": False # For simplicity, we'll get the full response at once
    }

    try:
        response = requests.post(ollama_url, data=json.dumps(payload))
        response.raise_for_status()
        response_data = response.json()
        return response_data.get("response", "")
    except requests.exceptions.RequestException as e:
        print(f"生成回應時發生錯誤: {e}")
        return ""

# 從 intro_embeddinggemma.txt 讀取中文內容
with open("intro_embeddinggemma.txt", "r", encoding="utf-8") as f:
    chinese_text = f.read()

# 將文本分割成句子或段落作為知識庫
corpus_sentences = []
paragraphs = chinese_text.split('\n')
for para in paragraphs:
    if not para.strip():
        continue
    # Split by common Chinese sentence-ending punctuation
    sentences_in_para = []
    temp_sentences = para.split('。')
    for s in temp_sentences:
        sentences_in_para.extend(s.split('！'))
    final_sentences = []
    for s in sentences_in_para:
        final_sentences.extend(s.split('？'))

    for s in final_sentences:
        s_stripped = s.strip()
        if s_stripped:
            corpus_sentences.append(s_stripped)

print("正在為知識庫中的句子生成嵌入向量...")
corpus_embeddings = []
for i, sentence in enumerate(corpus_sentences):
    print(f"處理句子 {i+1}/{len(corpus_sentences)}: {sentence[:20]}...")
    embedding = get_embedding(sentence)
    if embedding:
        corpus_embeddings.append((sentence, np.array(embedding)))
    else:
        print(f"警告: 無法為句子 '{sentence[:30]}...' 獲取嵌入向量")

print("知識庫嵌入完成。")

# 定義查詢
queries = [
    "EmbeddingGemma 支援幾種語言",
    "EmbeddingGemma 與 Gemma3n 的關聯是什麼",
    "EmbeddingGemma 的主要功能是什麼"
]

for query in queries:
    print(f"\n--- 處理查詢: {query} ---")
    query_embedding = get_embedding(query)

    if query_embedding is None:
        print("錯誤: 無法為查詢獲取嵌入向量。")
        continue

    query_embedding = np.array(query_embedding)

    similarities = []
    for sentence, sentence_embedding in corpus_embeddings:
        sim = cosine_similarity(query_embedding, sentence_embedding)
        similarities.append((sim, sentence))

    similarities.sort(key=lambda x: x[0], reverse=True)

    print("最相關的句子:")
    retrieved_sentences = []
    for sim, sentence in similarities[:3]: # 顯示前3個最相關的句子
        print(f"  相似度: {sim:.4f} - {sentence}")
        retrieved_sentences.append(sentence)

    # 增強生成部分
    print("\n正在生成回應...")
    generated_response = generate_response_with_ollama(query, retrieved_sentences)
    print(f"生成的回應:\n{generated_response}")