#!/usr/bin/env python3
"""
Split Ulysses into paragraphs, embed each with sentence-transformers,
compute pairwise cosine similarity, save top-K nearest neighbors per
paragraph for the motif explorer.

Outputs:
  data/paragraphs.json   - per-paragraph: text, episode, idx
  data/embeddings.npy    - n_para x 384 float32 matrix
  data/neighbors.json    - per-paragraph: list of (neighbor_idx, similarity)
                           top-K excluding self and same-episode duplicates
"""

import re
import json
from pathlib import Path
import numpy as np

PROJ = Path("/Users/patrickwilson/Desktop/ulysses_motifs")
ULYSSES = Path("/Users/patrickwilson/Desktop/ulysses.txt")
OUT_PARAS = PROJ / "data/paragraphs.json"
OUT_EMB = PROJ / "data/embeddings.npy"
OUT_NN = PROJ / "data/neighbors.json"

K = 10               # top-K neighbors per paragraph
MIN_PARA_CHARS = 80  # skip very short paragraphs (mostly noise)
MIN_PARA_WORDS = 12  # also skip ones with very few words (e.g. "Yes.")
EXCLUDE_SAME_EP_NEIGHBORS = False  # if True, only show motifs across episodes

EPISODE_TITLES = [
    "Telemachus", "Nestor", "Proteus",
    "Calypso", "Lotus Eaters", "Hades",
    "Aeolus", "Lestrygonians", "Scylla and Charybdis",
    "Wandering Rocks", "Sirens", "Cyclops",
    "Nausicaa", "Oxen of the Sun", "Circe",
    "Eumaeus", "Ithaca", "Penelope",
]


def split_into_episodes(text):
    matches = [(m.start(), int(m.group(1))) for m in re.finditer(r"\[\s*(\d+)\s*\]", text)]
    last_pos = {}
    for pos, n in matches:
        last_pos[n] = pos
    pos_per_ep = [last_pos[n] for n in range(1, 19)]
    end_marker = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", text)
    end_pos = end_marker.start() if end_marker else len(text)
    boundaries = pos_per_ep + [end_pos]
    eps = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        chunk = text[a:b]
        chunk = re.sub(r"^\s*\[\s*\d+\s*\]\s*\n", "", chunk, count=1)
        eps.append(chunk)
    return eps


def split_paragraphs(episode_text):
    """Split on blank lines, drop tiny ones."""
    raw = re.split(r"\n\s*\n", episode_text)
    out = []
    for p in raw:
        p_clean = re.sub(r"\s+", " ", p).strip()
        if len(p_clean) < MIN_PARA_CHARS: continue
        if len(p_clean.split()) < MIN_PARA_WORDS: continue
        out.append(p_clean)
    return out


def main():
    print("Loading + splitting Ulysses...")
    text = ULYSSES.read_text()
    eps = split_into_episodes(text)
    print(f"  18 episodes loaded, {sum(len(e) for e in eps):,} chars total")

    paragraphs = []  # list of dicts: {idx, episode_num, episode_title, ep_para_idx, text}
    for ep_num, (ep_title, ep_text) in enumerate(zip(EPISODE_TITLES, eps), start=1):
        paras = split_paragraphs(ep_text)
        for ep_para_idx, p_text in enumerate(paras):
            paragraphs.append({
                "idx": len(paragraphs),
                "episode_num": ep_num,
                "episode_title": ep_title,
                "ep_para_idx": ep_para_idx,
                "text": p_text,
            })
    print(f"  total paragraphs: {len(paragraphs):,}")
    print(f"  avg len: {sum(len(p['text']) for p in paragraphs)/len(paragraphs):.0f} chars")

    OUT_PARAS.parent.mkdir(parents=True, exist_ok=True)
    json.dump(paragraphs, open(OUT_PARAS, "w"))
    print(f"  -> {OUT_PARAS}")

    # ---------- Embedding ----------
    print("\nLoading sentence-transformer model (downloads ~80 MB on first run)...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print(f"  embedding dim: {model.get_sentence_embedding_dimension()}")

    print(f"\nEmbedding {len(paragraphs):,} paragraphs (this is the slow step)...")
    import time
    t0 = time.time()
    texts = [p["text"] for p in paragraphs]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True,
                              convert_to_numpy=True, normalize_embeddings=True)
    print(f"  done in {time.time()-t0:.1f}s; shape = {embeddings.shape}, dtype={embeddings.dtype}")
    np.save(OUT_EMB, embeddings.astype(np.float32))
    print(f"  -> {OUT_EMB}  ({OUT_EMB.stat().st_size/1e6:.1f} MB)")

    # ---------- Pairwise similarity + top-K neighbors ----------
    print(f"\nComputing pairwise cosine similarity ({len(paragraphs)}^2)...")
    # Embeddings are already normalized; cosine sim = dot product
    t0 = time.time()
    sim = embeddings @ embeddings.T  # n x n
    print(f"  done in {time.time()-t0:.1f}s; matrix shape={sim.shape}")

    print(f"\nFinding top-{K} neighbors per paragraph...")
    np.fill_diagonal(sim, -np.inf)  # exclude self
    if EXCLUDE_SAME_EP_NEIGHBORS:
        ep_arr = np.array([p["episode_num"] for p in paragraphs])
        same_ep = ep_arr[:, None] == ep_arr[None, :]
        sim[same_ep] = -np.inf

    # For each row, top-K
    topk_idx = np.argpartition(-sim, K, axis=1)[:, :K]
    # Sort each row's K by actual similarity (desc)
    neighbors = {}
    for i in range(len(paragraphs)):
        row_top = topk_idx[i]
        row_sims = sim[i, row_top]
        order = np.argsort(-row_sims)
        ordered_idx = row_top[order]
        ordered_sim = row_sims[order]
        neighbors[i] = [
            {"idx": int(j), "sim": float(s)}
            for j, s in zip(ordered_idx, ordered_sim)
            if s > -1e30  # filter out -inf (means no valid neighbor)
        ]

    json.dump(neighbors, open(OUT_NN, "w"))
    print(f"  -> {OUT_NN}  ({OUT_NN.stat().st_size/1e6:.1f} MB)")

    # ---------- Quick demo print ----------
    print(f"\n=== Sample motif: top-3 neighbors for first paragraph of Episode 14 (Oxen of the Sun) ===")
    # Find first paragraph of episode 14
    for p in paragraphs:
        if p["episode_num"] == 14:
            print(f"\nQuery [Ep 14, para {p['ep_para_idx']}]:")
            print(f"  {p['text'][:200]}{'...' if len(p['text']) > 200 else ''}")
            for j, nb in enumerate(neighbors[p["idx"]][:3]):
                np_para = paragraphs[nb["idx"]]
                print(f"\n  #{j+1}  sim={nb['sim']:.3f}  [Ep {np_para['episode_num']} {np_para['episode_title']}, para {np_para['ep_para_idx']}]")
                print(f"      {np_para['text'][:200]}{'...' if len(np_para['text']) > 200 else ''}")
            break


if __name__ == "__main__":
    main()
