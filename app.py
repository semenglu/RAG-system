import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from gigachat import GigaChat
import streamlit as st


# --- Чтение PDF ---
def load_pdf(path: str) -> str:
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


# --- Разбиение текста ---
def chunk_text(text: str, chunk_size: int = 500) -> list[str]:
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


# --- Поиск ---
def search(query: str, model, index, chunks: list[str], k: int = 3) -> list[str]:
    q_emb = model.encode([query])
    q_emb = np.array(q_emb, dtype="float32")
    _, indices = index.search(q_emb, k=k)
    return [chunks[i] for i in indices[0] if 0 <= i < len(chunks)]


# --- Streamlit UI ---
st.set_page_config(page_title="RAG по книге", page_icon="📚")
st.title("📚 RAG по книге")

# --- Загрузка книги ---
BOOK_PATH = "books/book1.pdf"

try:
    text = load_pdf(BOOK_PATH)
except Exception as e:
    st.error(f"Ошибка загрузки PDF: {e}")
    st.stop()

chunks = chunk_text(text)

if not chunks:
    st.error("Не удалось получить текст из PDF.")
    st.stop()

# --- Эмбеддинги ---
with st.spinner("Загружается модель эмбеддингов..."):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)
    embeddings = np.array(embeddings, dtype="float32")

# --- FAISS ---
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# --- GigaChat ---
giga = GigaChat(
    credentials="MDE5ZDgyYTUtMjRhOC03NWNhLWJiN2YtMWEwMTg3NzExOWJjOjY5N2IyMTc1LTExZTgtNDlhZi1iY2YxLTdhZDU4N2ZjOTgzYw==",
    verify_ssl_certs=False
)

query = st.text_input("Задай вопрос")

if query and query.strip():
    with st.spinner("Ищу ответ..."):
        context_chunks = search(query.strip(), model, index, chunks, k=3)
        context = "\n\n".join(context_chunks)

        prompt = f"""
Ты отвечаешь строго по предоставленному тексту.
Если точного ответа в тексте нет, напиши: "В документе не найдено".

Текст:
{context}

Вопрос:
{query.strip()}
"""

        try:
            response = giga.chat(prompt)
            answer = response.choices[0].message.content

            st.subheader("Ответ")
            st.write(answer)

            with st.expander("Показать найденные фрагменты"):
                for i, chunk in enumerate(context_chunks, 1):
                    st.markdown(f"**Фрагмент {i}:**")
                    st.write(chunk)
                    st.markdown("---")

        except Exception as e:
            st.error(f"Ошибка при обращении к GigaChat: {e}")