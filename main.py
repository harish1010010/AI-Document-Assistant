import json
import sqlite3
from datetime import date
from uuid import uuid4

from ollama import chat, embed


LLM_MODEL = "llama3.2"
EMBED_MODEL = "nomic-embed-text"
THRESHOLD = 0.5


def get_db():

    db = sqlite3.connect("documents.db")

    db.execute(
        "CREATE TABLE IF NOT EXISTS documents "
        "(name TEXT PRIMARY KEY, expiry TEXT)"
    )

    db.execute(
        "CREATE TABLE IF NOT EXISTS chunks "
        "(name TEXT, text TEXT, vector TEXT)"
    )

    return db


def split_text(text):

    chunks = []

    for i in range(0, len(text), 500):

        chunk = text[i:i + 600]

        chunks.append(chunk)

    return chunks


def get_embeddings(texts):

    response = embed(
        model=EMBED_MODEL,
        input=texts
    )

    return response.embeddings


def cosine_sim(a, b):

    dot = sum(x * y for x, y in zip(a, b))

    size_a = sum(x * x for x in a) ** 0.5

    size_b = sum(y * y for y in b) ** 0.5

    if size_a == 0 or size_b == 0:

        return 0

    return dot / (size_a * size_b)


def search(question, chunks, vectors):

    query_vector = get_embeddings([question])[0]

    results = []

    for chunk, vector in zip(chunks, vectors):

        score = cosine_sim(query_vector, vector)

        results.append((score, chunk))

    return sorted(results, reverse=True)


def find_expiry(text):

    messages = [
        {
            "role": "system",
            "content": (
                "Read the entire document carefully. "
                "Find the document's expiry date. "
                "The date may be written in any format. "
                "Copy the expiry date exactly as it appears. "
                "Do not confuse the issue date with the expiry date. "
                "Return only the expiry date. "
                "If no expiry date exists, return an empty string."
            )
        },
        {
            "role": "user",
            "content": text
        }
    ]

    response = chat(
        model=LLM_MODEL,
        messages=messages,
        options={"temperature": 0}
    )

    expiry = response.message.content.strip()

    if expiry:

        print("Expiry date:", expiry)

    else:

        print("No expiry date found.")

    return expiry


def calculate_days(expiry):

    messages = [
        {
            "role": "system",
            "content": (
                "Convert the given date into YYYY-MM-DD. "
                "Return only the converted date."
            )
        },
        {
            "role": "user",
            "content": expiry
        }
    ]

    response = chat(
        model=LLM_MODEL,
        messages=messages,
        options={"temperature": 0}
    )

    converted_date = response.message.content.strip()

    try:

        expiry_date = date.fromisoformat(converted_date)

        days_left = (expiry_date - date.today()).days

        return days_left

    except ValueError:

        return None


def add_document():

    filename = input("Enter document filename: ")

    try:

        with open(filename, "r", encoding="utf-8") as file:

            text = file.read()

    except FileNotFoundError:

        print("Document not found.")

        return

    if not text.strip():

        print("Document is empty.")

        return

    name = "Document_" + uuid4().hex[:8]

    expiry = find_expiry(text)

    chunks = split_text(text)

    vectors = get_embeddings(chunks)

    db = get_db()

    db.execute(
        "INSERT INTO documents VALUES (?, ?)",
        (name, expiry)
    )

    for chunk, vector in zip(chunks, vectors):

        chunk_text = f"[{name}] {chunk}"

        db.execute(
            "INSERT INTO chunks VALUES (?, ?, ?)",
            (name, chunk_text, json.dumps(vector))
        )

    db.commit()

    db.close()

    print("\nDocument saved successfully.")

    print("Document ID:", name)


def list_documents():

    db = get_db()

    rows = db.execute(
        "SELECT name, expiry FROM documents"
    ).fetchall()

    db.close()

    if not rows:

        print("No documents stored.")

        return

    for name, expiry in rows:

        print("\nDocument ID:", name)

        if not expiry:

            print("No expiry date found.")

            continue

        print("Expiry date:", expiry)

        days_left = calculate_days(expiry)

        if days_left is None:

            print("Unable to calculate remaining days.")

            continue

        if days_left < 0:

            status = "Expired"

        elif days_left <= 60:

            status = "Renew soon"

        else:

            status = "Active"

        print("Days left:", days_left)

        print("Status:", status)


def ask_question():

    question = input("Enter your question: ")

    db = get_db()

    rows = db.execute(
        "SELECT text, vector FROM chunks"
    ).fetchall()

    db.close()

    if not rows:

        print("Add a document first.")

        return

    chunks = []

    vectors = []

    for text, vector in rows:

        chunks.append(text)

        vectors.append(json.loads(vector))

    results = search(question, chunks, vectors)

    extracts = ""

    for score, chunk in results[:3]:

        if score >= THRESHOLD:

            extracts = extracts + chunk + "\n"

    if not extracts:

        print("No relevant information found.")

        return

    messages = [
        {
            "role": "system",
            "content": (
                "Answer using only these documents. "
                "If the answer is unavailable, say so.\n"
                + extracts
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    response = chat(
        model=LLM_MODEL,
        messages=messages,
        options={"temperature": 0}
    )

    print("\nAnswer:", response.message.content)


def main():

    while True:

        print("\n===== AI Document Assistant =====")

        print("1. Add Document")

        print("2. View Documents")

        print("3. Ask Question")

        print("4. Exit")

        choice = input("Enter your choice: ")

        if choice == "1":

            add_document()

        elif choice == "2":

            list_documents()

        elif choice == "3":

            ask_question()

        elif choice == "4":

            print("Exiting AI Document Assistant.")

            break

        else:

            print("Invalid choice.")


if __name__ == "__main__":

    main()
