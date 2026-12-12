"""Load test: many users classifying Hindi / Hinglish sentences at once.

locust -f tools/locustfile.py --headless -u 64 -r 16 -t 60s --host http://localhost:8000
"""

import json
import random
from pathlib import Path

from locust import FastHttpUser, constant, task

ROWS = [json.loads(l)["text"] for l in Path(__file__).resolve().parents[1].joinpath("data/processed/test.jsonl").open(encoding="utf-8")]


class Reader(FastHttpUser):
    wait_time = constant(0)

    @task
    def classify(self):
        self.client.post("/v1/classify", json={"text": random.choice(ROWS)}, name="/v1/classify")
