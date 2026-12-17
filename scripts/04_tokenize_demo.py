"""Step 4: see what the cross-encoder actually reads.

Both sentences go in TOGETHER as one sequence:  [CLS] sentence A [SEP] sentence B [SEP]
Run:  python scripts/04_tokenize_demo.py
"""
import pathlib
import yaml
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/project.yaml").read_text())
tok = AutoTokenizer.from_pretrained(CFG["transformer"]["checkpoint"])

pairs = [
    ("Flights from New York to Florida", "Flights from Florida to New York"),
    ("Mayor rejects closure plan", "Closure plan rejected by mayor"),
    ("US unveils plan", "us unveils plan"),
]
for a, b in pairs:
    enc = tok(a, b)
    print(f"\nA: {a}\nB: {b}")
    print("tokens        :", tok.convert_ids_to_tokens(enc["input_ids"]))
    print("input_ids     :", enc["input_ids"])
    print("attention_mask:", enc["attention_mask"])

print("\nNotes:")
print(" - [CLS] starts the pair; its final vector feeds the 2-class head.")
print(" - [SEP] marks where sentence A ends and B begins.")
print(" - Words not in the vocabulary split into pieces marked '##'.")
print(" - Cased model: 'US' and 'us' get different ids.")
print("Step 4 OK")
