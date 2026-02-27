## Theju – Assessment Submission

This repository contains my solution for the FAQ RAG + MCP technical exercise. It implements a minimal Retrieval-Augmented Generation (RAG) system over a small FAQ corpus and exposes it as a single MCP tool, `ask_faq`, suitable for MCP-compatible clients such as Claude Desktop.

### Project Overview
- `rag_core.py`: RAG core logic. Loads markdown FAQs from `faqs/`, chunks them (~200 characters), embeds chunks with OpenAI, retrieves the top-k most similar chunks using cosine similarity, and calls an LLM to answer while citing source filenames.
- `mcp_server.py`: MCP server wrapper using `fastmcp`. Exposes a single tool:
  - **Name**: `ask_faq`
  - **Input**:
    - `question` (string, required)
    - `top_k` (number, optional; defaults to 4; values outside 1–10 are clamped to 4)
  - **Output**:
    - `{"answer": "string", "sources": ["filename1.md", "filename2.md"]}`
- `faqs/`: Example markdown FAQs (auth, SSO, employee policy).
- `requirements.txt`: Python dependencies.

### Local Setup
```bash
cd /path/to/RAG_MCP_Skeleton

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Set your own OpenAI key (not included in this repo):

```bash
export OPENAI_API_KEY="sk-...your-openai-key..."
```

### CLI Smoke Test
```bash
source .venv/bin/activate
export OPENAI_API_KEY="sk-...your-openai-key..."
python rag_core.py
```

You should see the FAQs load, embeddings created, and then:

```text
RAG system ready!
Enter your question:
```

Ask a question such as `What is the leave policy?` and you will receive JSON with an `"answer"` and a `"sources"` list containing at least two filenames when available.

### MCP Usage with Claude Desktop

1. Find the Python in the virtualenv:

```bash
cd /path/to/RAG_MCP_Skeleton
source .venv/bin/activate
which python   # e.g. /Users/you/RAG_MCP_Skeleton/.venv/bin/python
```

2. Edit `~/Library/Application Support/Claude/claude_desktop_config.json` to add:

```json
{
  "mcpServers": {
    "faq-rag": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": [
        "/absolute/path/to/mcp_server.py"
      ],
      "env": {
        "OPENAI_API_KEY": "sk-...your-openai-key..."
      }
    }
  }
}
```

3. Restart Claude Desktop and call the `ask_faq` tool, for example:

```json
{
  "question": "What is the leave policy?",
  "top_k": 4
}
```

Claude will show the raw JSON tool response plus a summarized explanation.

> Note: This repository contains no API keys. Reviewers should configure `OPENAI_API_KEY` in their own environment and in the MCP config when testing.


For reviewers :
Smoke Test:

![CLI smoke test](assets/smoke%20test.png)

Claude Desktop: 

![Claude ask_faq 1](assets/claude.png)
![Claude ask_faq 2](assets/claude_1.png)
![Claude ask_faq 3](assets/claude_2.png)

