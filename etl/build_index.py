import os
import json
import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pdf_parser import extract_text, extract_tables


PDF_PATH = "data/State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf"
VECTOR_DB_PATH = "vector_db"
TABLE_INDEX_PATH = "vector_db/table_index.json"


def parse_number(x):

    if x is None:
        return None

    s = str(x).strip()

    if not s:
        return None

    s = s.replace(",", "").replace("\u202f", "")

    if s.endswith("%"):
        try:
            return float(s[:-1])
        except:
            return None

    try:
        if "." in s:
            return float(s)
        return int(s)
    except:
        import re
        m = re.search(r"[-+]?\d[\d\.]*", s)
        if m:
            val = m.group(0)
            try:
                if "." in val:
                    return float(val)
                return int(val)
            except:
                return None

    return None


def table_to_text_rows(df, page):

    rows = []

    # clean column names
    headers = []

    for i, c in enumerate(df.columns):

        if c is None or str(c).lower() == "nan":
            headers.append(f"col_{i}")
        else:
            headers.append(str(c).strip())

    df.columns = headers

    for _, r in df.iterrows():

        cells = []

        for h in headers:

            val = r.get(h)

            if val is None:
                continue

            text = str(val).strip()

            if text and text.lower() not in ["nan", "none"]:
                cells.append(f"{h}: {text}")

        if cells:

            rows.append({
                "page": page,
                "text": " | ".join(cells),
                "type": "table"
            })

    return rows


def parse_and_index_tables(table_docs):

    rows_out = []

    for td in table_docs:

        page = td.get("page", "unknown")
        df = td.get("df")

        if df is None or df.empty:
            continue

        # clean column headers
        headers = []
        for i, c in enumerate(df.columns):

            if c is None or str(c).lower() == "nan":
                headers.append(f"column_{i}")
            else:
                headers.append(str(c).replace("\n", " ").strip())

        df.columns = headers

        # convert each row to natural text
        for _, r in df.iterrows():

            cells = []

            for h in headers:

                val = r.get(h)

                if val is None:
                    continue

                text = str(val).strip()

                if not text or text.lower() == "nan":
                    continue

                cells.append(f"{h}: {text}")

            if cells:

                row_text = " | ".join(cells)

                rows_out.append({
                    "page": page,
                    "text": row_text
                })

    os.makedirs(os.path.dirname(TABLE_INDEX_PATH), exist_ok=True)

    with open(TABLE_INDEX_PATH, "w", encoding="utf8") as f:
        json.dump(rows_out, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(rows_out)} table rows to {TABLE_INDEX_PATH}")

    return rows_out


def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for doc in documents:

        page = doc.get("page", "unknown")
        text = str(doc.get("text", "")).strip()

        if not text:
            continue

        splits = splitter.split_text(text)

        for idx, chunk in enumerate(splits):

            chunk = chunk.strip()

            if len(chunk) < 60:
                continue

            chunks.append({
                "chunk_id": f"p{page}_c{idx}",
                "text": chunk,
                "page": page,
                "type": doc.get("type", "text")
            })

    return chunks


def main():

    print("\n========== ETL PIPELINE START ==========\n")

    print("Extracting PDF text...")
    text_docs = extract_text(PDF_PATH)

    print("Extracting tables...")
    table_docs = extract_tables(PDF_PATH)

    print(f"Text sections: {len(text_docs)}")
    print(f"Tables extracted: {len(table_docs)}")

    table_text_docs = []

    for t in table_docs:

        df = t.get("df")

        if df is None:
            continue

        rows = table_to_text_rows(df, t["page"])
        table_text_docs.extend(rows)

    documents = text_docs + table_text_docs

    print(f"Total document sections: {len(documents)}")

    print("\nChunking documents...")
    chunks = chunk_documents(documents)

    print(f"Chunks created: {len(chunks)}")

    print("\nLoading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating embeddings...")

    embeddings = model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        show_progress_bar=True
    )

    print("\nCreating Chroma vector database...")

    client = chromadb.PersistentClient(path=VECTOR_DB_PATH)

    try:
        client.delete_collection("cyber_report")
        print("Existing collection removed")
    except:
        print("No previous collection found")

    collection = client.create_collection("cyber_report")

    print("\nInserting chunks into vector database...")

    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=[e.tolist() for e in embeddings],
        metadatas=[{
            "page": c["page"],
            "type": c["type"],
            "chunk_id": c["chunk_id"],
            "source": "Cyber Ireland 2022 Report",
            "snippet": c["text"][:200]
        } for c in chunks]
    )

    parsed_rows = parse_and_index_tables(table_docs)

    print("\n========== ETL SUMMARY ==========")
    print(f"Pages processed: {len(text_docs)}")
    print(f"Tables processed: {len(table_docs)}")
    print(f"Chunks indexed: {len(chunks)}")
    print(f"Structured rows saved: {len(parsed_rows)}")

    print("\nVector database created successfully!")

    print("\n========== ETL PIPELINE COMPLETE ==========\n")


if __name__ == "__main__":
    main()