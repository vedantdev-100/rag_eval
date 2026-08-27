git clone <repo>
cd rag-eval
uv sync
cp .env.example .env
uv run python src/setup_model.py
uv run python src/main.py
