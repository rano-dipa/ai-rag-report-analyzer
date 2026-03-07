# Patronus Cyber Report Agent

## Overview

This project implements a Retrieval Augmented Generation (RAG) agent
that answers questions about the report:

State of the Cyber Security Sector in Ireland 2022

The system allows users to query a large PDF report through a web
interface. It combines document retrieval, table reasoning, and
mathematical computation using a language model and tool execution.

Core capabilities:

-   Semantic document retrieval
-   Understanding information inside tables
-   Mathematical reasoning through Python execution
-   Interactive querying via a simple frontend

------------------------------------------------------------------------

# Environment Setup

This project was developed using Python 3.11.

Create a virtual environment:

``` bash
python3.11 -m venv .venv
```

Activate the environment.

Mac / Linux

``` bash
source .venv/bin/activate
```

Windows

``` bash
.venv\Scripts\activate
```

------------------------------------------------------------------------

# Install Dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

# Configure Environment Variables

Create a `.env` file in the project root.

Example:

GEMINI_API_KEY=your_gemini_api_key_here

If the hardcoded key already present in the code works, no change is
required. Otherwise generate your own Gemini API key.

------------------------------------------------------------------------

# Build the ETL Database

``` bash
python etl/build_index.py
```

The ETL pipeline performs:

1.  PDF text extraction
2.  Table extraction
3.  Table normalization
4.  Document chunking
5.  Embedding generation
6.  Vector database creation

Example output:

========== ETL SUMMARY ========== Pages processed: 39 Tables processed:
30 Chunks indexed: \~240 Vector database created successfully

------------------------------------------------------------------------

# Run Backend

``` bash
uvicorn app.main:app --reload
```

Server runs at:

http://127.0.0.1:8000

------------------------------------------------------------------------

# Open Frontend

Open:

frontend/index.html

Enter queries in the UI to interact with the agent.

------------------------------------------------------------------------

# Example Test Queries

## Test 1 --- Factual Retrieval

Query:

How many cyber security professionals work in Ireland?

Answer:

There are 7,351 cyber security professionals working across Ireland's
cyber security sector (Page 17).

------------------------------------------------------------------------

## Test 2 --- Table Retrieval

Query:

How many cyber security offices are located in Dublin?

Answer:

There are 397 cyber security offices located in Dublin (Page 15).

------------------------------------------------------------------------

## Test 3 --- Mathematical Reasoning

Query:

What CAGR is required to grow from 8086 jobs in 2022 to 17000 by 2030?

Generated Python code:

``` python
baseline = 8086
target = 17000
years = 8
result = (target / baseline) ** (1 / years) - 1
```

Final answer:

To reach 17,000 jobs by 2030 from a base of 8,086 in 2022, a compound
annual growth rate of approximately 9.73% is required.

------------------------------------------------------------------------

# Project Directory Structure

patronus-agent

│

├── app

│ ├── agent

│ │ ├── controller.py

│ │ ├── graph.py

│ │ ├── nodes.py

│ │ └── tools.py

│ │

│ ├── llm

│ │ └── gemini_llm.py

│ │

│ ├── tools

│ │ └── python_executor.py

│ │

│ ├── retriever.py

│ └── main.py

│

├── etl

│ ├── build_index.py

│ └── pdf_parser.py

│

├── data

│ └── State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf

│

├── frontend

│ └── index.html

│

├── vector_db

├── logs

├── requirements.txt

└── README.md

------------------------------------------------------------------------

# ETL Pipeline

## PDF Parsing

The PDF is processed using:

-   pdfplumber
-   pandas

Both text and tables are extracted.

------------------------------------------------------------------------

## Text Chunking Strategy

Extracted text is split before embedding using:

RecursiveCharacterTextSplitter

Configuration:

chunk_size = 1200\
chunk_overlap = 250

### Why this configuration

Early experiments used chunk sizes between 400--600 characters. This
caused:

-   statistics to be separated from explanatory sentences
-   retrieval returning incomplete context
-   weaker LLM answers

Increasing chunk size to 1200 improved retrieval because:

-   statistics remain grouped with explanation
-   contextual paragraphs stay intact
-   fewer fragments appear in retrieval results

The overlap of 250 characters ensures sentences split at boundaries
remain available in neighboring chunks.

------------------------------------------------------------------------

## Table Normalization

PDF tables vary significantly in structure. Instead of forcing strict
schemas, each table row is converted into natural language style text.

Example representation:

Region: Dublin \| Offices: 397 \| Dedicated Firms: 100 \| Diversified
Firms: 297

Advantages:

-   no dependency on fixed column structure
-   robust to inconsistent PDF formatting
-   easier for LLM reasoning

------------------------------------------------------------------------

## Embedding Generation

Embeddings are generated using:

SentenceTransformer

Model used:

all-MiniLM-L6-v2

These embeddings capture semantic meaning of document chunks.

------------------------------------------------------------------------

## Vector Database

Embeddings are stored using ChromaDB.

Collection:

cyber_report

This allows efficient similarity search during retrieval.

------------------------------------------------------------------------

# Agent Architecture

System pipeline:

User Query\
↓\
Retriever\
↓\
Reasoning Node\
↓\
Python Tool (if required)\
↓\
Final Answer

------------------------------------------------------------------------

## Reasoning Node

The reasoning node decides how the query should be handled.

A planning prompt asks the LLM to choose between:

-   retrieval
-   table lookup
-   calculation

The LLM returns a JSON decision such as:

{"action":"retrieval"}

Depending on the result:

-   retrieval → vector database search
-   calculation → Python code generation and execution
-   table lookup → table-derived context reasoning

This modular design allows the agent to combine document retrieval with
tool execution.

------------------------------------------------------------------------

# Model Selection

Initial development attempted to use a local language model.

However, local models produced:

-   poor long context reasoning
-   incorrect number extraction
-   unreliable Python code generation

Because of these issues, the system was switched to:

Gemini (gemini-3-flash-preview)

Gemini significantly improved:

-   instruction following
-   reasoning over retrieved context
-   valid code generation
-   consistent answer formatting

------------------------------------------------------------------------

# Development Challenges

Several approaches were tested before reaching the final pipeline.

### Hardcoded Table Extraction

Early attempts tried extracting specific columns like:

-   region
-   pure_play
-   national_avg

This failed because PDF tables vary heavily in format.

### Strict Table Schema Parsing

Inferring table schemas also failed because some tables contain
narrative content rather than numeric metrics.

### Final Solution

Convert table rows into natural text representations. This proved much
more robust and simplified the ETL pipeline.

------------------------------------------------------------------------

# Execution Logs / Agent Trace

The agent's reasoning steps are logged in:

logs/llm_trace.jsonl

Each entry records:

-   user query
-   retrieved context
-   LLM output
-   execution stage

Example trace entry:

{ "stage": "reasoning", "query": "How many cyber security professionals
work in Ireland?", "context": "...retrieved text...", "llm_output":
"There are 7,351 cyber security professionals..." }

These logs demonstrate the agent's internal reasoning process and tool
usage.

------------------------------------------------------------------------

# Limitations

While the current system performs well for the provided queries, several
limitations remain.

## Table Extraction Reliability

PDF tables vary significantly in structure. The current approach
converts table rows into text rather than enforcing strict schemas.

Future improvements:

-   use specialized PDF table parsers such as Camelot or Tabula
-   apply schema inference for structured storage

## Retrieval Accuracy

The retrieval system relies on vector similarity using MiniLM
embeddings.

Limitations include:

-   semantic drift for very short queries
-   potential retrieval of partially relevant chunks

Future improvements:

-   hybrid search combining BM25 and embeddings
-   reranking models

## LLM Dependency

The system relies on Gemini for reasoning and code generation.

Future improvements:

-   multi-model support
-   fallback models

## Limited Tooling

The current agent only uses one external tool: Python execution for
mathematical queries.

Future improvements:

-   structured table query tool
-   analytics tools
-   SQL querying over extracted tables

## Scalability

The current system is optimized for a single PDF report.

For production deployment:

-   support multiple document indexes
-   deploy scalable vector databases (Pinecone / Weaviate)
-   introduce caching layers
-   add monitoring and observability tools

------------------------------------------------------------------------

# AI Assistance Disclosure

AI tools were used during development for:

-   generating portions of boilerplate code
-   debugging implementation issues
-   suggesting prompt improvements

However, the overall architecture and pipeline design were independently
designed by the developer, including:

-   the RAG architecture
-   ETL pipeline design
-   chunking strategy
-   reasoning node design
-   Python execution integration
