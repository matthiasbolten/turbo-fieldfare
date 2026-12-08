"""Effect of `ignore_merges` and of the missing NFC normalizer in the Qwen4
tokenizer, measured with the Python `tokenizers` library.

Usage: python -I tokenizer_compare.py <qwen4 tokenizer.json> <qwen3.6 tokenizer.json> <repo_root>
swift-transformers ignores `ignore_merges`, so the Swift tokenizer behaves
like the `false` variant; zero differences on the corpus mean it matches.
"""
import glob
import json
import sys
import unicodedata

from tokenizers import Tokenizer

q4_path, q36_path, repo = sys.argv[1:4]
spec = json.load(open(q4_path))
q4 = Tokenizer.from_str(json.dumps(spec))
spec["model"]["ignore_merges"] = False
q4_merges = Tokenizer.from_str(json.dumps(spec))
q36 = Tokenizer.from_file(q36_path)

texts = [open(p, encoding="utf-8", errors="replace").read()
         for p in sorted(glob.glob(repo + "/**/*.md", recursive=True) + glob.glob(repo + "/Sources/**/*.swift", recursive=True))
         if "/.build/" not in p and "/scratch/" not in p]
texts += ["Grüße aus Köln – naïve café, Ålesund, Zürich.", "日本語のテキストと中文混合 한국어 텍스트",
          "Привет, мир! Ελληνικά, עברית, العربية", "emoji 👩🏽‍💻🚀 and math ∑ x² ≤ ∞",
          "    indented\tcode\n\n\nfn main() { println!(\"hi\"); }", "a" * 500, "1234567890" * 20,
          "https://example.com/path?q=1&x=%20 user@example.com", "  multiple   spaces   ",
          "é vs é", unicodedata.normalize("NFD", "Grüße aus Köln, Ålesund, naïve café")]
tokens = diff_merges = diff_q36 = 0
for t in texts:
    a = q4.encode(t, add_special_tokens=False).ids
    tokens += len(a)
    diff_merges += a != q4_merges.encode(t, add_special_tokens=False).ids
    if a != q36.encode(t, add_special_tokens=False).ids:
        diff_q36 += 1
        print("differs from Qwen 3.6:", repr(t[:60]), "NFC" if unicodedata.normalize("NFC", t) == t else "not NFC")
print(f"{len(texts)} texts, {tokens} tokens")
print(f"ignore_merges true vs false: {diff_merges} texts differ")
print(f"Qwen4 vs Qwen 3.6: {diff_q36} texts differ")
sys.exit(0 if diff_merges == 0 else 1)
