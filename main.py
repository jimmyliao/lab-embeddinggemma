from embedding_utils import get_embedding

if __name__ == "__main__":
    example_prompt = "Ollama is a powerful tool for running LLMs locally."
    embedding = get_embedding(example_prompt)

    if embedding:
        print("\n成功取得嵌入向量！")
        print(f"向量前 5 維: {embedding[:5]}")
        print(f"向量總維度: {len(embedding)}")
    else:
        print("\n未能取得嵌入向量。請檢查錯誤訊息。")