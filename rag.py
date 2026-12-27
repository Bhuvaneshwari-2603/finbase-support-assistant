"""PDF -> section-aware chunks -> hybrid retrieval (BM25 + MiniLM vectors, rank fusion)."""
import glob, os, re
import numpy as np, pdfplumber
from rank_bm25 import BM25Okapi

HEAD = re.compile(r"^(Section [\d.]+:.*|\d+\.\d+ .+|(FAQ|Q)[ -]?\d+.*)$")
tok = lambda s: re.findall(r"[a-z0-9.%,]*[a-z0-9%]", s.lower())

def load_chunks(size=900):
    chunks, seen = [], set()
    for path in sorted(glob.glob("data/*.pdf")):
        section, buf, page, title = "Introduction", [], 1, None
        def flush():
            body = "\n".join(buf).strip()
            buf.clear()
            key = (path, section, body)
            if len(body) > 40 and key not in seen:
                seen.add(key)
                chunks.append(dict(source=os.path.basename(path), title=title, page=page,
                                   section=section, text=f"{title} | {section}\n{body}"))
        with pdfplumber.open(path) as pdf:
            for n, p in enumerate(pdf.pages, 1):
                for line in (p.extract_text() or "").split("\n"):
                    line = line.strip().replace("■", "₹")
                    title = title or line
                    if not line or "(#section" in line:
                        continue
                    if HEAD.match(line):
                        flush(); section, page = line, n
                    elif sum(map(len, buf)) + len(line) > size:
                        tail = buf[-1:]; flush(); buf.extend(tail); page = n
                    buf.append(line)
            flush()
    return chunks

class Index:
    def __init__(self):
        self.chunks = load_chunks()
        texts = [c["text"] for c in self.chunks]
        self.bm25 = BM25Okapi([tok(t) for t in texts])
        self.model = None
        if os.getenv("USE_VECTORS", "1") == "1":
            from fastembed import TextEmbedding
            self.model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
            self.vecs = self.norm(list(self.model.embed(texts, batch_size=32)))

    @staticmethod
    def norm(v):
        v = np.array(v)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def search(self, query, k=5):
        kw = self.bm25.get_scores(tok(query))
        ranks, best = [np.argsort(-kw)], None
        if self.model:
            sim = self.vecs @ self.norm(list(self.model.embed([query])))[0]
            ranks.append(np.argsort(-sim)); best = float(sim.max())
            if best < float(os.getenv("MIN_SIM", "0.25")):
                return []
        elif kw.max() <= 0:
            return []
        score = {}
        for order in ranks:
            for r, i in enumerate(order[:20]):
                score[int(i)] = score.get(int(i), 0) + 1 / (60 + r)
        return [self.chunks[i] for i in sorted(score, key=score.get, reverse=True)[:k]]
