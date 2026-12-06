.PHONY: install test lint app demo
install:
	pip install -e ".[dev]"
test:
	pytest -q
lint:
	ruff check .
app:
	streamlit run app/streamlit_app.py
demo:
	XRAY_BACKEND=mock python -m xray_agent.cli $(IMG) --modality chest
