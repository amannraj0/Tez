# Local equivalents of the GitHub Actions pipeline (CPU only; the teacher takes ~1 h on 4 cores)
export PYTHONPATH := src
PY := .venv/bin/python

setup:      ## Python env + website packages
	uv venv -p 3.12 .venv && uv pip install -r requirements/train.txt -r requirements/serve.txt pytest ruff locust && cd web && npm ci
data:       ## download, verify, clean and split SentiMix + IndicSentiment
	$(PY) -m tez.data
teacher:    ## fine-tune MuRIL (full) and with LoRA
	$(PY) -m tez.pipeline teacher --mode full && $(PY) -m tez.pipeline teacher --mode lora
students:   ## distil 2 / 4 / 6-layer students and the labels-only ablation
	for L in 2 4 6; do $(PY) -m tez.pipeline student --layers $$L; done; $(PY) -m tez.pipeline student --layers 4 --no-kd
optimize:   ## ONNX + INT8, benchmark everything, error analysis, pick + export the production model
	$(PY) -m tez.pipeline optimize
llm:        ## stretch: Qwen2.5-0.5B + LoRA
	$(PY) -m tez.llm
test:       ## lint + tests
	.venv/bin/ruff check src tests tools && $(PY) -m pytest -q
web:        ## build the website
	cd web && npm run build
serve:      ## API + website on http://localhost:8000
	.venv/bin/uvicorn tez.serving.app:app --port 8000
loadtest:   ## Locust, batching on vs off (needs Docker)
	docker build -t tez:local . && $(PY) tools/loadtest.py --image tez:local
.PHONY: setup data teacher students optimize llm test web serve loadtest
