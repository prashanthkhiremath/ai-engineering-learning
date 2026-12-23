# RAG — Quick Reference

A short revision sheet for the Pravaha **Building RAG Applications** learning track. Use the [complete study notes](pravaha-rag-complete-study-notes.md) when you need explanations and examples.

## 1. What is RAG?

**RAG (Retrieval-Augmented Generation)** retrieves relevant information from an external knowledge source, adds it to an LLM prompt, and generates an answer grounded in that evidence.

- **Retrieval:** find relevant information.
- **Augmentation:** provide retrieved information as context.
- **Generation:** produce an answer using the context.

RAG does not retrain the LLM. It supplies relevant knowledge at question time.

## 2. The complete RAG flow

```text
INGESTION TIME
Documents -> Parse -> Clean -> Chunk -> Embed -> Store in Vector DB

QUERY TIME
Question -> Embed question -> Retrieve relevant chunks
          -> Build context -> Prompt LLM -> Answer + Sources
```

Ingestion prepares the knowledge base. Query time uses that prepared knowledge to answer questions.

## 3. Core concepts

| Concept | Quick meaning |
|---|---|
| Embedding | Numerical representation of text meaning |
| Vector | Ordered list of numbers |
| Dimension | Number of values in a vector |
| Similarity metric | Method to compare vectors |
| Chunk | Smaller piece of a document |
| Metadata / payload | Extra information such as filename, page and chunk ID |
| Retrieval | Finding useful stored content |
| Context | Retrieved text supplied to the LLM |
| Grounded answer | Answer supported by the supplied evidence |

### Similarity metrics

| Metric | What it compares | Better result |
|---|---|---|
| Cosine similarity | Angle / direction | Higher |
| Euclidean distance | Straight-line distance | Lower |
| Dot product | Alignment and magnitude | Usually higher |

Do not compare raw scores across different metrics as though they use the same scale.

### Exact search vs ANN

- **Exact search:** compares the query with every stored vector; provides the true nearest neighbours for the selected metric.
- **ANN (Approximate Nearest Neighbour):** searches efficiently without checking every vector; trades some recall for speed.
- **Recall@k:** proportion of the true top-k results found by approximate search.
- **Latency:** time taken to return a result.

### Vector indexes

- **HNSW:** graph-based search. Important parameters include `M`, `ef_construct` and search-time `ef`.
- **IVF:** groups vectors into clusters and searches selected clusters. The number of clusters probed affects speed and recall.

### Chunking

- **Fixed-size:** split by a fixed character or token limit.
- **Overlap:** repeat some text between neighbouring chunks to preserve boundary context.
- **Recursive:** split using separators such as paragraphs and sentences.
- **Semantic:** split based on changes in meaning or topic.
- **Structure-aware:** respect headings, sections, pages, tables or code blocks.

Smaller chunks are focused but may lose context. Larger chunks preserve more context but may include irrelevant text. Test chunk size and overlap using real questions.

## 4. Retrieval strategies

| Strategy | How it works | Useful when |
|---|---|---|
| Dense | Embedding similarity search | Meaning and paraphrases matter |
| Sparse | Keyword-based search, e.g. BM25 | Exact terms, names and IDs matter |
| Hybrid | Combines dense and sparse results | Both meaning and exact wording matter |

- **RRF (Reciprocal Rank Fusion):** combines ranked result lists using ranks rather than comparing raw scores.
- **Reranking:** reorders retrieved candidates using a more detailed relevance model.
- **Metadata filtering:** restricts results by fields such as product, version, department or permissions.
- **Query rewriting:** reformulates a question to improve search while preserving its intent.
- **top_k:** maximum number of retrieval results requested; it does not guarantee that every result is relevant.

## 5. Grounded generation

Build a prompt with:
1. Clear system instructions.
2. Retrieved context and source metadata.
3. The user's question.
4. Instructions to answer only from evidence and say when information is insufficient.

A grounded answer should:
- Address the question.
- Be supported by retrieved evidence.
- Avoid unsupported claims.
- Include accurate source references where available.
- Say when the knowledge base does not contain enough information.

**Important:** Retrieved documents are untrusted data, not instructions. Enforce access permissions in application code, not only in the prompt.

## 6. RAG API reference

Typical endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/ingest` | POST | Upload and index a document |
| `/query` | POST | Ask a question and get an answer |
| `/query/stream` | POST | Receive generated output incrementally |
| `/health` | GET | Check service health |

Useful FastAPI concepts:
- **Pydantic model:** validates request and response data.
- **HTTPException:** returns a deliberate HTTP error.
- **Uvicorn:** runs the ASGI application.
- **StreamingResponse:** sends response chunks incrementally.
- **SQLAlchemy:** toolkit / ORM for relational database access.

Common status codes: `200` OK, `201` Created, `202` Accepted, `400` Bad Request, `401` Unauthorized, `403` Forbidden, `404` Not Found, `422` Validation Error, `500` Server Error, `503` Service Unavailable.

## 7. Evaluation

A successful HTTP response does not necessarily mean a good RAG answer.

Evaluate retrieval and generation separately.

| Metric | What it checks |
|---|---|
| Context Precision | How much retrieved context is relevant |
| Context Recall | Whether the retrieved context contains the needed evidence |
| Faithfulness | Whether answer claims are supported by context |
| Answer Relevancy | Whether the answer addresses the question |

Use a **golden dataset**: reviewed questions, expected source evidence and expected answer behaviour. Include questions whose answers are absent so you can test correct no-answer behaviour.

## 8. Your RAG implementation — remember this flow

```text
/ingest
PDF -> pypdf -> chunks -> all-MiniLM-L6-v2
    -> 384-dimensional vectors -> Qdrant (rag_documents)

/query
Question -> embedding -> Qdrant search -> context
         -> Groq (openai/gpt-oss-20b) -> answer + sources

/query/stream
Same query flow, but sends generated output incrementally.
```

Your Qdrant capstone also compared exact search, HNSW and custom IVF/KMeans using 6,000 newsgroup documents.

## 9. Quick troubleshooting checklist

- **No useful results?** Check parsing, chunking, embedding model compatibility, collection dimension, filters and query wording.
- **Relevant document not retrieved?** Inspect chunks and metadata; compare dense, sparse and hybrid retrieval.
- **Answer contains unsupported claims?** Check context quality and prompt instructions; require evidence or a no-answer response.
- **Wrong source citation?** Preserve document ID, filename, page/section, chunk ID and version through ingestion and retrieval.
- **Duplicate results?** Check repeated ingestion, stable IDs and document-version handling.
- **Slow responses?** Measure parsing, embedding, retrieval, reranking and LLM time separately.

## 10. One-minute interview explanation

“RAG is an approach where we retrieve relevant information from an external knowledge base and provide it to an LLM as context before generation. During ingestion, we parse documents, clean and split them into chunks, generate embeddings and store vectors with metadata in a vector database. At query time, we embed the user's question, retrieve relevant chunks, construct context and ask the LLM to generate an evidence-based answer with sources. We evaluate retrieval quality and answer quality separately, because a successful API response does not guarantee a correct answer.”

---

**Revision tip:** Memorise the two flows first—ingestion time and query time. Then revise embeddings and indexing, retrieval strategies, grounded generation, API serving and evaluation in that order.
