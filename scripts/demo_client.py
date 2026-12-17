"""Demo client: what a newsroom tool would send to the API.  Run while the API is up:
    python scripts/demo_client.py            (default http://localhost:8000)
"""
import json, sys, urllib.error, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"


def call(method, path, body=None):
    req = urllib.request.Request(URL + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


print("GET /health ->", *call("GET", "/health"))
print("GET /version ->", *call("GET", "/version"))
cases = [
    ("Mayor rejects closure plan", "Closure plan rejected by mayor"),        # same story, new words
    ("Editor interviews mayor", "Mayor interviews editor"),                  # same words, roles swapped
    ("Mayor rejects closure plan", "Mayor approves closure plan"),          # action flipped
    ("Officials say storm could hit the coast", "Officials say storm will hit the coast"),  # certainty
]
for a, b in cases:
    status, out = call("POST", "/compare", {"sentence_a": a, "sentence_b": b})
    print(f"\nPOST /compare  A: {a}\n               B: {b}\n  -> {status} {json.dumps(out, indent=2)}")
status, out = call("POST", "/compare", {"sentence_a": "word " * 300, "sentence_b": "word"})
print(f"\nOverlength request -> {status} {out}")
status, out = call("POST", "/compare", {"sentence_a": "   ", "sentence_b": "Hello"})
print(f"Blank request      -> {status} (validation error, as designed)")
