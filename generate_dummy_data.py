import json
import os

texts = [
    {
        "text": "This Agreement is entered into by Acme Corp and Beta Ltd on January 1, 2024. The total cost is $50,000. It is governed by the laws of California.",
        "entities": [
            ("Acme Corp", "PARTY"),
            ("Beta Ltd", "PARTY"),
            ("January 1, 2024", "DATE"),
            ("$50,000", "AMOUNT"),
            ("California", "JURISDICTION")
        ]
    },
    {
        "text": "ABC Inc agrees to pay XYZ LLC the sum of 100,000 USD by October 31, 2025. This contract falls under the jurisdiction of New York.",
        "entities": [
            ("ABC Inc", "PARTY"),
            ("XYZ LLC", "PARTY"),
            ("100,000 USD", "AMOUNT"),
            ("October 31, 2025", "DATE"),
            ("New York", "JURISDICTION")
        ]
    },
    {
        "text": "Between Global Tech and Local Solutions, signed on 12/12/2023 for a fine of $5,000 in Texas.",
        "entities": [
            ("Global Tech", "PARTY"),
            ("Local Solutions", "PARTY"),
            ("12/12/2023", "DATE"),
            ("$5,000", "AMOUNT"),
            ("Texas", "JURISDICTION")
        ]
    }
]

os.makedirs("data/annotated", exist_ok=True)
with open("data/annotated/contracts.jsonl", "w", encoding="utf-8") as f:
    for item in texts:
        text = item["text"]
        entities = []
        for ent_text, label in item["entities"]:
            start = text.find(ent_text)
            if start != -1:
                end = start + len(ent_text)
                entities.append([start, end, label])
        f.write(json.dumps({"text": text, "entities": entities}) + "\n")
print("Generated data/annotated/contracts.jsonl")
