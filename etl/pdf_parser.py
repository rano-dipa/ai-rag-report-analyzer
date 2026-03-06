import pdfplumber
import pandas as pd


def extract_text(pdf_path):

    documents = []

    with pdfplumber.open(pdf_path) as pdf:

        for page_num, page in enumerate(pdf.pages, start=1):

            text = page.extract_text()

            if text and text.strip():
                documents.append({
                    "text": text,
                    "page": page_num,
                    "type": "text"
                })

    return documents


def extract_tables(pdf_path):

    tables = []

    with pdfplumber.open(pdf_path) as pdf:

        for page_num, page in enumerate(pdf.pages, start=1):

            raw_tables = page.extract_tables()

            if not raw_tables:
                continue

            for table in raw_tables:

                if not table or len(table) < 2:
                    continue

                try:
                    df = pd.DataFrame(table[1:], columns=table[0])
                except Exception:
                    continue

                if df.empty:
                    continue

                tables.append({
                    "page": page_num,
                    "df": df
                })

    return tables