import os
from pathlib import Path
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from gigachat import GigaChat
import streamlit as st


# --- Чтение одного PDF ---
def load_pdf(path: str) -> str:
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


# --- Разбиение текста на чанки ---
def chunk_text(text: str, chunk_size: int = 500) -> list[str]:
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


# --- Загрузка всех PDF из папки ---
def load_all_pdfs(folder_path: str) -> list[dict]:
    all_chunks = []

    folder = Path(folder_path)
    pdf_files = sorted(folder.glob("*.pdf"))

    for pdf_file in pdf_files:
        try:
            text = load_pdf(str(pdf_file))
            chunks = chunk_text(text)

            for chunk in chunks:
                all_chunks.append({
                    "source": pdf_file.name,
                    "text": chunk
                })

        except Exception as e:
            st.warning(f"Не удалось обработать файл {pdf_file.name}: {e}")

    return all_chunks


# --- Поиск ---
def search(query: str, model, index, chunk_records: list[dict], k: int = 3) -> list[dict]:
    q_emb = model.encode([query])
    q_emb = np.array(q_emb, dtype="float32")

    _, indices = index.search(q_emb, k=k)

    results = []
    for i in indices[0]:
        if 0 <= i < len(chunk_records):
            results.append(chunk_records[i])

    return results


# --- Streamlit UI ---
st.set_page_config(page_title="RAG по книгам", page_icon="📚")
st.title("📚 RAG по нескольким PDF")

BOOKS_FOLDER = "books"

if not os.path.exists(BOOKS_FOLDER):
    st.error(f"Папка '{BOOKS_FOLDER}' не найдена.")
    st.stop()

# --- Загрузка PDF ---
with st.spinner("Загружаю PDF-файлы..."):
    chunk_records = load_all_pdfs(BOOKS_FOLDER)

if not chunk_records:
    st.error("Не удалось получить текст ни из одного PDF.")
    st.stop()

st.success(f"Загружено файлов: {len(list(Path(BOOKS_FOLDER).glob('*.pdf')))}")
st.info(f"Всего фрагментов: {len(chunk_records)}")

chunks = [item["text"] for item in chunk_records]

# --- Эмбеддинги ---
with st.spinner("Загружается модель эмбеддингов и строится индекс..."):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)
    embeddings = np.array(embeddings, dtype="float32")

# --- FAISS ---
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# --- GigaChat ---
giga = GigaChat(
    credentials="ТВОИ_ДАННЫЕ_СЮДА",
    verify_ssl_certs=False
)

query = st.text_input("Задай вопрос")

if query and query.strip():
    with st.spinner("Ищу ответ..."):
        found_chunks = search(query.strip(), model, index, chunk_records, k=3)

        context_parts = []
        for item in found_chunks:
            context_parts.append(f"Источник: {item['source']}\nТекст: {item['text']}")

        context = "\n\n".join(context_parts)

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
                for i, item in enumerate(found_chunks, 1):
                    st.markdown(f"**Фрагмент {i}**")
                    st.markdown(f"**Источник:** {item['source']}")
                    st.write(item["text"])
                    st.markdown("---")

        except Exception as e:
            st.error(f"Ошибка при обращении к GigaChat: {e}")