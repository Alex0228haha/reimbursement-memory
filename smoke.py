import os
import json
from dotenv import load_dotenv
from mem0 import Memory

load_dotenv()

config = {
    "llm": {
        "provider": "deepseek",
        "config": {
            "model": "deepseek-chat",
            "api_key": os.getenv("DEEPSEEK_API_KEY"),
        },
    },
    "embedder": {
        "provider": "huggingface",
        "config": {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
        },
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "reimbursement_smoke",
            "embedding_model_dims": 384,
            "path": "./data/qdrant_smoke",
        },
    },
}

memory = Memory.from_config(config)

facts = [
    ("Booking estimate for Hong Kong to Tokyo flight is HKD 3200.", {"type": "booking_email", "trip_id": "TRIP-001"}),
    ("Final invoice from airline is HKD 3450.", {"type": "invoice", "trip_id": "TRIP-001"}),
    ("Taxi receipt to airport is HKD 280.", {"type": "receipt", "trip_id": "TRIP-001"}),
]

print("=== ADD RESULTS ===")
for text, meta in facts:
    res = memory.add(text, user_id="demo_user", metadata=meta)
    print(json.dumps(res, indent=2, ensure_ascii=False))

print("\n=== SEARCH RESULTS ===")
hits = memory.search("What is the final invoice amount?", filters={"user_id": "demo_user"}, limit=3)
print(json.dumps(hits, indent=2, ensure_ascii=False))
