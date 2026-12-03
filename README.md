# MediAssist AI — Medical Symptom Info Assistant

An educational Streamlit prototype demonstrating a retrieval-augmented medical information assistant with a simple, explainable agent controller.

## Features

- Streamlit presentation interface
- Nine curated medical topic documents
- Sentence Transformers embeddings and FAISS similarity search
- Keyword-overlap filter to reject unrelated retrievals
- Rule-based agent routing for emergency phrase screening, topic-list requests, and RAG retrieval
- Source links and retrieval details in the interface
- Two generation modes:
  - **Local:** Ollama with `llama3:latest`
  - **Hosted:** Google Gemini API (configurable through Streamlit secrets)

> **Safety:** This is an academic demonstration, not a medical device or a clinical triage tool. The keyword-based emergency check can miss emergencies or flag non-emergencies. Do not use it to make health decisions, and never delay urgent care to use it.

## Run locally with Ollama (default)

1. Install Ollama and make sure `llama3:latest` is available:

   ```powershell
   ollama pull llama3
   ollama list
   ```

2. Create and activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Start the Streamlit app (Ollama should already be running):

   ```powershell
   streamlit run app.py
   ```

5. Open `http://localhost:8501`.

The first RAG initialization downloads the `all-MiniLM-L6-v2` sentence-transformer model if it is not cached already. The embedding model is used by FAISS retrieval; Llama 3 generates the answer.

## Run locally with Gemini (optional)

Create `.streamlit/secrets.toml` locally (this file is ignored by Git) with:

```toml
AI_PROVIDER = "gemini"
GEMINI_API_KEY = "YOUR_API_KEY"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

Then run `streamlit run app.py`. To return to local Ollama mode, remove the `AI_PROVIDER` setting or set it to `"ollama"`.

Create a Gemini API key in Google AI Studio: https://aistudio.google.com/apikey

**Privacy warning:** Google's current Gemini documentation lists a free tier for Gemini 3.5 Flash-Lite, and states that free-tier submitted content may be used to improve Google products. Do not send real patient information, personally identifying information, or actual health records through this free-tier demo. Use fictional test questions only. Quotas and eligibility can vary by account and region. Review current terms and limits before use.

## Deploy on Streamlit Community Cloud

1. Push the project files to your GitHub repository. Do not upload `venv/`, `.env`, or `.streamlit/secrets.toml`.
2. In Streamlit Community Cloud, connect your GitHub account and grant repository access. Private repositories are supported after granting the additional access requested by Streamlit.
3. Create a new app and select:
   - Repository: your `MediAssist-AI` repository
   - Branch: `main`
   - Main file path: `app.py`
4. In **Advanced settings / Secrets**, paste:

   ```toml
   AI_PROVIDER = "gemini"
   GEMINI_API_KEY = "YOUR_API_KEY"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```

5. Select Python 3.12 (the Community Cloud default is currently Python 3.12) and deploy.
6. Once deployed, review app privacy settings. The app can be made public for anyone with the link; a private GitHub repository does not by itself require the deployed app to be private.

Useful documentation:
- Streamlit Community Cloud: https://docs.streamlit.io/deploy/streamlit-community-cloud
- Streamlit secrets: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management
- Gemini API quickstart: https://aistudio.google.com/docs/get-started
- Gemini 3.5 Flash-Lite model and pricing: https://aistudio.google.com/docs/models/gemini-3.5-flash-lite

## Project files

- `app.py` — Streamlit UI and RAG/agent orchestration
- `agent.py` — transparent rule-based decision routing
- `rag.py` — document loading, chunking, embeddings, FAISS indexing and hybrid retrieval
- `llm.py` — provider adapter for local Ollama or hosted Gemini
- `medical_documents/medical_knowledge.txt` — nine concise educational topic summaries with source URLs
- `requirements.txt` — Python dependencies
- `.streamlit/secrets.example.toml` — safe configuration template (contains no real key)

## Limitations

- The knowledge base is small and cannot reliably answer questions outside its documents.
- The retrieval score is a similarity signal, not medical confidence.
- Keyword-based emergency screening is not validated triage and may miss important presentations.
- The app does not establish diagnoses or provide treatment recommendations.
- The Streamlit-hosted version uses an external AI API for generation; all question text included in a prompt is sent to that provider. Use fictional demonstration prompts only with the free-tier configuration described above.
- Streamlit Community Cloud has resource and usage limits. The first deployment may take longer while dependencies and the embedding model download.
