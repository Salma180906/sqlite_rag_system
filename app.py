import string
import numpy as np
import re
import ollama
import sqlite3
from dataclasses import dataclass
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# DOCUMENT STRUCTURE
# -----------------------------
@dataclass
class Document:
    id: str
    text: str
    source: str = ""


# -----------------------------
# SQLITE DATABASE SETUP
# -----------------------------
def init_db():
    conn = sqlite3.connect("cit.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            text TEXT,
            source TEXT
        )
    """)

    conn.commit()
    return conn


def insert_documents(conn, docs: List[Document]):
    cursor = conn.cursor()
    for doc in docs:
        cursor.execute("""
            INSERT OR REPLACE INTO documents (id, text, source)
            VALUES (?, ?, ?)
        """, (doc.id, doc.text, doc.source))
    conn.commit()


def load_documents_from_db(conn) -> List[Document]:
    cursor = conn.cursor()
    cursor.execute("SELECT id, text, source FROM documents")
    rows = cursor.fetchall()

    return [Document(id=row[0], text=row[1], source=row[2]) for row in rows]


# -----------------------------
# LOAD & CHUNK TEXT FILE
# -----------------------------
def load_text_file(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        chunks = re.split(r'\n(?=[A-Z\s]+$)', content, flags=re.MULTILINE)
        chunks = [c.strip() for c in chunks if len(c.strip()) > 10]

        return [Document(id=f"chunk_{i}", text=c, source=filepath)
                for i, c in enumerate(chunks)]

    except FileNotFoundError:
        print(f"Error: '{filepath}' not found.")
        return []


# -----------------------------
# TF-IDF RETRIEVAL
# -----------------------------
class SimpleTfidfRAG:
    def __init__(self, docs: List[Document]):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 3),
            lowercase=True
        )
        self.doc_matrix = self.vectorizer.fit_transform([d.text for d in docs])

    def retrieve(self, query, top_k=2):
        q_vec = self.vectorizer.transform([query.lower()])
        sims = cosine_similarity(q_vec, self.doc_matrix).flatten()

        indices = np.argsort(sims)[::-1][:top_k]
        return [(self.docs[i], float(sims[i])) 
                for i in indices if sims[i] > 0.01]


# -----------------------------
# EXACT TEXT STATISTICS
# -----------------------------
def get_stats(text):
    return {
        "alphabets": sum(c.isalpha() for c in text),
        "words": len(text.split()),
        "punctuations": sum(1 for c in text if c in string.punctuation),
        "fullstops": text.count('.')
    }


# -----------------------------
# ASK OLLAMA
# -----------------------------
def ask_ollama(context, question):
    prompt = f"""
You must answer ONLY from the given context.
Do not use outside knowledge.

Context:
{context}

Question:
{question}

Answer clearly:
"""

    response = ollama.chat(
        model="phi",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]


# -----------------------------
# MAIN PROGRAM
# -----------------------------
def main():
    print("=== CIT COIMBATORE RAG SYSTEM (SQLite Enabled) ===")

    conn = init_db()

    # Load text and insert into SQLite
    docs_from_file = load_text_file("cit.txt")
    if not docs_from_file:
        return

    insert_documents(conn, docs_from_file)

    # Load from SQLite instead of memory
    docs = load_documents_from_db(conn)

    rag = SimpleTfidfRAG(docs)
    print(f"Indexed {len(docs)} sections successfully.")

    while True:
        query = input("\nAsk about CIT (or type 'exit'): ").strip()

        if query.lower() == "exit":
            break
        if not query:
            continue

        results = rag.retrieve(query)

        if not results:
            print("No relevant information found.")
            continue

        combined_context = "\n\n".join([doc.text for doc, _ in results])

        if any(word in query.lower() for word in 
               ["word", "alphabet", "punctuation", "full stop", "character"]):

            total_stats = {
                "alphabets": 0,
                "words": 0,
                "punctuations": 0,
                "fullstops": 0
            }

            for doc, _ in results:
                stats = get_stats(doc.text)
                for key in total_stats:
                    total_stats[key] += stats[key]

            print("\n=== EXACT STATISTICS ===")
            print(f"Alphabets: {total_stats['alphabets']}")
            print(f"Words: {total_stats['words']}")
            print(f"Punctuations: {total_stats['punctuations']}")
            print(f"Full Stops: {total_stats['fullstops']}")

        else:
            print("\n=== OLLAMA ANSWER ===")
            answer = ask_ollama(combined_context, query)
            print(answer)

    conn.close()


if __name__ == "__main__":
    main()