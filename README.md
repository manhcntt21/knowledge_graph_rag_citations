# Knowledge Graph RAG Citations

[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

Knowledge Graph RAG Citations is a Streamlit app that turns PDF documents (especially PowerPoint-exported slides) into a Neo4j knowledge graph and answers questions with verifiable slide-level citations.

## What this project does

- Ingests PDF files, including slide decks exported from PowerPoint.
- Processes text and image-rich slides using configurable vision backends.
- Extracts entities and relationships with LLMs.
- Stores graph data in Neo4j for multi-hop retrieval.
- Provides Q&A with citation evidence in a Streamlit UI.

## Why this is useful

- Better reasoning across slides via graph relationships.
- Transparent citations tied to source slides.
- Works well for decks containing diagrams/charts/images.
- Modular codebase split into `pdf`, `llm`, `graph`, `cache`, and `ui` packages.

## Project layout

```text
knowledge_graph_rag_citations/
├── src/knowledge_graph_rag_citations/
│   ├── app.py
│   ├── cache/
│   ├── graph/
│   ├── llm/
│   ├── models/
│   ├── pdf/
│   └── ui/
├── requirements.txt
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```

## Prerequisites

From the repository files, the app expects:

- Python 3.12+
- Neo4j database
- Ollama for local models (and optional vLLM/cloud vision backends)
- Optional: Docker + Docker Compose

## Quick start (local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/knowledge_graph_rag_citations/app.py
```

Open `http://localhost:8501`.

## Environment variables

Common variables used by the app and compose setup:

- `NEO4J_URI` (default: `bolt://localhost:7687`)
- `NEO4J_USER` (default: `neo4j`)
- `NEO4J_PASSWORD` (default: `password`)
- `OLLAMA_HOST` (default: `http://localhost:11434`)
- `VLLM_HOST` (optional)
- `VLLM_API_KEY` (optional)

## Docker Compose

Run all services defined in `docker-compose.yml` (Neo4j, Ollama, vLLM, Streamlit):

```bash
docker compose up --build
```

Then open `http://localhost:8501`.

## Typical workflow

1. Upload a PDF in the Upload tab.
2. Configure Neo4j, text model, vision backend, and DPI in the sidebar.
3. Process slides to build/update the knowledge graph.
4. Ask questions in the Q&A tab.
5. Review citations and graph stats in the UI.

## Development notes

Install as editable package if needed:

```bash
pip install -e .
```

The repository currently includes app code and dependencies; test/lint tooling is not fully documented in the provided files.

## Contributing

Contributions are welcome via pull requests. Keep changes focused and include clear context in PR descriptions.

## License

See `LICENSE` if present in your repository.

