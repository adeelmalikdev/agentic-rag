# AGENTIC RAG

RAG-based admission chatbot that uses xAI (Grok) and ChromaDB to retrieve and answer university admission questions.

## Features
- Document ingestion and chunking via xAI
- Vector storage with ChromaDB
- Retriever tool for agent access

## Tech Stack
- Python
- ChromaDB
- xAI (OpenAI-compatible SDK)

## Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation
```bash
git clone https://github.com/yourusername/agentic_rag.git
cd agentic_rag
# install dependencies
pip install -r requirements.txt
```

### Configuration
Copy `.env.example` to `.env` and fill in your values:
```bash
cp .env.example .env
```

### Running the Project
```bash
python admission_chatbot.py
```

## Usage
Run `python admission_chatbot.py` after populating `.env` with `XAI_API_KEY`.

## Contributing
Pull requests are welcome. For major changes, please open an issue first.

## License
MIT
