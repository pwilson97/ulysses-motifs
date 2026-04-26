#!/usr/bin/env python3
"""
Rare cooperative word pairs in Ulysses.

Replaces the old "all-pairs" approach with two filters that target what Joyce
critics actually mean by "leitmotif":

  1. Proper-noun filter (capitalization heuristic). Drops bloom, stephen,
     dedalus, boylan, holles, lombard, henry, simon, christ, lord, mayor.
     A token is "proper" if it appears capitalized mid-sentence in >60% of
     its mid-sentence appearances (with >=3 mid-sentence samples).

  2. Rare-word filter. Drops pairs where both words are common; at least one
     word must have global count <= MAX_RARE. This biases toward Joyce's
     marked vocabulary (agenbite, dreamy, creamy, snotgreen, parallax).

The cooperativity z + novelty rerank pipeline is unchanged.

Outputs:
  data/rare_pairs.json
  data/proper_nouns.txt   (the detected proper-noun list, for transparency)
"""

import json
import re
import time
import math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

PROJ = Path("/Users/patrickwilson/Desktop/ulysses_motifs")
PARAS = PROJ / "data/paragraphs.json"
OUT = PROJ / "data/rare_pairs.json"
OUT_PROPER = PROJ / "data/proper_nouns.txt"

WINDOW = 10
N_PERMS = 200          # back to 200; filtered candidate set is small enough
MIN_GLOBAL = 3
MIN_LEMMA_LEN = 4
MIN_OBSERVED = 3
MAX_BOTH = 100         # BOTH words in a pair must have global count <= this
                       # (drops gravity-well pairs like good/much, time/last)
KEEP_TOP = 500
KWIC_MAX = 25
KWIC_HALF = 8
PWM_HALF = 10
PWM_TOPK = 5
PWM_MIN_OCC = 3

# Proper-noun heuristic params
PROPER_MIN_MIDSENT = 3
PROPER_CAPRATIO = 0.60

import nltk
from nltk.corpus import stopwords as nltk_stop
from nltk.stem import WordNetLemmatizer
LEMM = WordNetLemmatizer()
STOP = set(nltk_stop.words("english"))
STOP |= {"upon", "would", "could", "should", "us", "one", "two", "may", "must",
         "said", "says", "say", "saying", "ye", "thy", "thee", "thou", "shall",
         "let", "go", "going", "come", "came", "go", "now", "then", "well",
         "like", "looked", "looking", "look", "see", "seen", "saw", "made",
         "make", "way", "back", "old", "new", "yes", "no",
         "dont", "don", "didnt", "wont", "ive", "youve", "weve",
         "thing", "things", "much", "many", "very"}


def lemmatize(tok):
    cands = [LEMM.lemmatize(tok, pos=p) for p in ("n", "v", "a")]
    cands = [c for c in cands if c]
    return min(cands, key=len) if cands else tok


def tokenize(text):
    text = text.replace("’", "'").replace("‘", "'")
    return re.findall(r"[a-zA-Z][a-zA-Z']*", text)


def detect_proper_nouns(paragraphs):
    """Heuristic: a token is a proper noun if when it appears mid-sentence
       (i.e. not as the first token after sentence-ending punctuation), it is
       capitalized in >PROPER_CAPRATIO of those occurrences."""
    midsent_total = Counter()
    midsent_cap = Counter()
    for p in paragraphs:
        text = p["text"].replace("’", "'").replace("‘", "'")
        # split on sentence-final punctuation
        sentences = re.split(r"[.!?]+\s+", text)
        for sent in sentences:
            words = re.findall(r"[A-Za-z][A-Za-z']*", sent)
            for i, w in enumerate(words):
                if i == 0: continue   # sentence-initial; capitalization not informative
                wl = w.lower()
                midsent_total[wl] += 1
                if w[0].isupper():
                    midsent_cap[wl] += 1
    proper = set()
    for w, total in midsent_total.items():
        if total >= PROPER_MIN_MIDSENT:
            ratio = midsent_cap[w] / total
            if ratio > PROPER_CAPRATIO:
                proper.add(w)
    return proper


def build_corpus(paragraphs, proper_nouns):
    paras_lemmas, paras_orig = [], []
    lc = Counter()
    for p in paragraphs:
        toks = tokenize(p["text"])
        lemmas = []
        for t in toks:
            tl = t.lower()
            if tl in STOP or len(tl) < MIN_LEMMA_LEN or tl in proper_nouns:
                lemmas.append("")
            else:
                lm = lemmatize(tl)
                # also check if lemma is a proper noun (sometimes lemma differs)
                if len(lm) < MIN_LEMMA_LEN or lm in proper_nouns:
                    lemmas.append("")
                else:
                    lemmas.append(lm)
        paras_lemmas.append(lemmas)
        paras_orig.append(toks)
        for lm in lemmas:
            if lm: lc[lm] += 1
    return paras_lemmas, paras_orig, lc


def enumerate_pairs(paras_lemmas, lemma_counts):
    """All within-window content-lemma pairs, with the rare-word constraint."""
    pair_obs = Counter()
    pair_paras = defaultdict(set)
    for pidx, lemmas in enumerate(paras_lemmas):
        content = [(i, lm) for i, lm in enumerate(lemmas) if lm and lemma_counts[lm] >= MIN_GLOBAL]
        n = len(content)
        for ai in range(n):
            ia, la = content[ai]
            for bi in range(ai + 1, n):
                ib, lb = content[bi]
                if ib - ia > WINDOW: break
                if la == lb: continue
                # rare-pair constraint: BOTH words must not be gravity wells
                if lemma_counts[la] > MAX_BOTH or lemma_counts[lb] > MAX_BOTH: continue
                pair = (la, lb) if la < lb else (lb, la)
                pair_obs[pair] += 1
                pair_paras[pair].add(pidx)
    return pair_obs, pair_paras


def compute_pwm(paras_orig_lower, anchor_positions):
    pos_counts = {p: Counter() for p in range(-PWM_HALF, PWM_HALF + 1)}
    total = len(anchor_positions)
    for pidx, pa in anchor_positions:
        toks = paras_orig_lower[pidx]
        for rp in range(-PWM_HALF, PWM_HALF + 1):
            ai = pa + rp
            if 0 <= ai < len(toks):
                pos_counts[rp][toks[ai]] += 1
    return pos_counts, total


def collect_anchor_positions(paras_lemmas, a, b):
    out = []
    for pidx, lemmas in enumerate(paras_lemmas):
        if a not in lemmas or b not in lemmas: continue
        pa = [i for i, lm in enumerate(lemmas) if lm == a]
        pb = [i for i, lm in enumerate(lemmas) if lm == b]
        seen_a = set()
        for ia in pa:
            for ib in pb:
                if abs(ib - ia) <= WINDOW:
                    if ia not in seen_a:
                        out.append((pidx, ia))
                        seen_a.add(ia)
                    break
    return out


def collect_spacing(paras_lemmas, paras_orig, paragraphs_meta, a, b):
    spacings, kwic = [], []
    for pidx, lemmas in enumerate(paras_lemmas):
        pa = [i for i, lm in enumerate(lemmas) if lm == a]
        pb = [i for i, lm in enumerate(lemmas) if lm == b]
        if not pa or not pb: continue
        seen = set()
        for ia in pa:
            best = None
            for ib in pb:
                if ia == ib: continue
                d = ib - ia
                if abs(d) > WINDOW: continue
                key = (min(ia, ib), max(ia, ib))
                if key in seen: continue
                if best is None or abs(d) < abs(best[0]):
                    best = (d, ib, key)
            if best is not None:
                d, ib, key = best
                seen.add(key)
                spacings.append(int(d))
                lo = max(0, min(ia, ib) - KWIC_HALF)
                hi = min(len(paras_orig[pidx]), max(ia, ib) + KWIC_HALF + 1)
                ctx_tokens = paras_orig[pidx][lo:hi]
                marks = []
                for k, t in enumerate(ctx_tokens):
                    abs_i = lo + k
                    marks.append("hit" if abs_i == ia or abs_i == ib else "normal")
                meta = paragraphs_meta[pidx]
                kwic.append({
                    "para_idx": pidx,
                    "ep_num": meta["episode_num"],
                    "ep_title": meta["episode_title"],
                    "ep_para_idx": meta["ep_para_idx"],
                    "spacing": int(d),
                    "tokens": ctx_tokens,
                    "marks": marks,
                })
    return spacings, kwic


def main():
    paragraphs = json.load(open(PARAS))
    print(f"loaded {len(paragraphs):,} paragraphs")

    print("\ndetecting proper nouns via capitalization heuristic ...")
    proper = detect_proper_nouns(paragraphs)
    print(f"  flagged {len(proper):,} proper-noun tokens")
    OUT_PROPER.write_text("\n".join(sorted(proper)) + "\n")
    print(f"  -> {OUT_PROPER}")
    sample = sorted(proper)[:30]
    print(f"  sample: {sample}")
    # check known cases
    expected = ['bloom', 'stephen', 'dedalus', 'boylan', 'holles', 'lombard', 'simon', 'christ', 'mulligan', 'leopold']
    missing = [w for w in expected if w not in proper]
    extra = [w for w in expected if w in proper]
    print(f"  expected proper nouns hit: {extra}")
    if missing:
        print(f"  expected proper nouns MISSED: {missing}")

    print("\ntokenize + lemmatize (proper nouns dropped, stopwords dropped) ...")
    t0 = time.time()
    paras_lemmas, paras_orig, lemma_counts = build_corpus(paragraphs, proper)
    print(f"  {time.time()-t0:.1f}s, {len(lemma_counts):,} unique content lemmas, "
          f"{sum(lemma_counts.values()):,} total content tokens")

    print(f"\nenumerating pairs (window +/-{WINDOW}, BOTH words with global count <= {MAX_BOTH}) ...")
    t0 = time.time()
    pair_obs, pair_paras = enumerate_pairs(paras_lemmas, lemma_counts)
    print(f"  {time.time()-t0:.1f}s, {len(pair_obs):,} unique pair candidates")

    pair_observed = {p: c for p, c in pair_obs.items() if c >= MIN_OBSERVED}
    pair_paras = {p: pair_paras[p] for p in pair_observed}
    print(f"  {len(pair_observed):,} pairs survive obs >= {MIN_OBSERVED}")

    print(f"\nbuilding null distribution: {N_PERMS} within-paragraph permutations ...")
    t0 = time.time()
    rng = np.random.default_rng(42)
    all_lemmas = sorted({lm for lemmas in paras_lemmas for lm in lemmas if lm})
    lid = {lm: i + 1 for i, lm in enumerate(all_lemmas)}
    para_arr = []
    for lemmas in paras_lemmas:
        arr = np.array([lid.get(lm, 0) for lm in lemmas], dtype=np.int32)
        para_arr.append(arr)

    pair_list = list(pair_observed.keys())
    pair_ids = [(lid[a], lid[b]) for a, b in pair_list]
    pair_paras_list = [list(pair_paras[p]) for p in pair_list]

    null_counts = np.zeros((len(pair_list), N_PERMS), dtype=np.int32)
    for perm in range(N_PERMS):
        if perm % 25 == 0:
            print(f"  perm {perm}/{N_PERMS}  ({time.time()-t0:.0f}s elapsed)")
        shuffled = [arr[rng.permutation(len(arr))] if len(arr) > 1 else arr for arr in para_arr]
        for k, (ida, idb) in enumerate(pair_ids):
            n = 0
            for pidx in pair_paras_list[k]:
                arr = shuffled[pidx]
                pa = np.where(arr == ida)[0]
                pb = np.where(arr == idb)[0]
                if pa.size == 0 or pb.size == 0: continue
                d = pb[None, :] - pa[:, None]
                m = (np.abs(d) <= WINDOW)
                n += int(m.sum())
            null_counts[k, perm] = n
    print(f"  permutations done in {time.time()-t0:.0f}s")

    null_mean = null_counts.mean(axis=1)
    null_sd_emp = null_counts.std(axis=1, ddof=1)
    null_sd_floor = np.sqrt(null_mean + 1.0)
    null_sd = np.maximum(null_sd_emp, null_sd_floor)
    obs_arr = np.array([pair_observed[p] for p in pair_list], dtype=np.float32)
    z = (obs_arr - null_mean) / null_sd
    emp_p = ((null_counts >= obs_arr[:, None]).sum(axis=1) + 1) / (N_PERMS + 1)

    print(f"\nloading sentence-transformer for word-level cosine ...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    needed = sorted({lem for p in pair_list for lem in p})
    print(f"  embedding {len(needed):,} unique lemmas ...")
    t0 = time.time()
    embs = model.encode(needed, normalize_embeddings=True, show_progress_bar=False,
                        batch_size=128, convert_to_numpy=True)
    emb_dict = dict(zip(needed, embs))
    print(f"  {time.time()-t0:.1f}s")

    cos_sim = np.array([float(emb_dict[a] @ emb_dict[b]) for a, b in pair_list], dtype=np.float32)
    cos_clip = np.clip(cos_sim, -1.0, 1.0)
    novelty = z * (1.0 - cos_clip)

    order = np.argsort(-novelty)
    keep = order[:KEEP_TOP]

    print(f"\ncollecting spacing + KWIC + PWM for top {len(keep)} pairs ...")
    paras_orig_lower = [[t.lower() for t in toks] for toks in paras_orig]
    bg_counts = Counter()
    for toks in paras_orig_lower:
        bg_counts.update(toks)
    bg_total = sum(bg_counts.values())
    bg_freq = {w: c / bg_total for w, c in bg_counts.items()}
    pseudo = 0.5 / bg_total

    out_pairs = []
    for k in keep:
        a, b = pair_list[k]
        spacings, kwic = collect_spacing(paras_lemmas, paras_orig, paragraphs, a, b)
        kwic_capped = kwic[:KWIC_MAX]
        anchors = collect_anchor_positions(paras_lemmas, a, b)
        pwm = None
        if len(anchors) >= PWM_MIN_OCC:
            pos_counts, total = compute_pwm(paras_orig_lower, anchors)
            pwm_serialized = {}
            for rp, ctr in pos_counts.items():
                if not ctr: continue
                ranked = []
                for w, c in ctr.items():
                    f = c / total
                    bgf = bg_freq.get(w, pseudo)
                    ic = f * math.log2(max(f / bgf, 1e-9)) if f > 0 else 0
                    ranked.append({"w": w, "c": c, "f": f, "ic": ic})
                ranked.sort(key=lambda x: -x["ic"])
                pwm_serialized[str(rp)] = ranked[:PWM_TOPK]
            pwm = {"total": total, "by_pos": pwm_serialized}

        out_pairs.append({
            "a": a, "b": b,
            "obs": int(obs_arr[k]),
            "null_mean": float(null_mean[k]),
            "null_sd": float(null_sd[k]),
            "z": float(z[k]),
            "p": float(emp_p[k]),
            "cos_sim": float(cos_sim[k]),
            "novelty": float(novelty[k]),
            "n_paras": int(len(pair_paras[(a, b)])),
            "global_a": int(lemma_counts[a]),
            "global_b": int(lemma_counts[b]),
            "spacings": spacings,
            "kwic": kwic_capped,
            "kwic_total": len(kwic),
            "pwm": pwm,
        })

    out = {
        "params": {
            "version": "rare_pairs",
            "filters": "no proper nouns + BOTH words with global count <= MAX_BOTH",
            "max_both": MAX_BOTH,
            "proper_noun_count": len(proper),
            "window": WINDOW, "n_perms": N_PERMS,
            "min_global": MIN_GLOBAL, "min_lemma_len": MIN_LEMMA_LEN,
            "min_observed": MIN_OBSERVED,
            "kept": len(out_pairs), "candidates_scored": len(pair_list),
            "embedding_model": "all-MiniLM-L6-v2",
            "novelty_formula": "z * (1 - cos_sim)",
        },
        "pairs": out_pairs,
    }
    json.dump(out, open(OUT, "w"))
    print(f"\n  -> {OUT}  ({OUT.stat().st_size/1e6:.1f} MB)")

    print(f"\n=== top 30 by NOVELTY ===")
    print(f"{'rank':>4}  {'pair':<32} {'obs':>4}  {'z':>5}  {'cos':>5}  {'novelty':>7}  {'global_a/b':<12}")
    for r, p in enumerate(out_pairs[:30], 1):
        pair_str = f"{p['a']} / {p['b']}"
        gstr = f"{p['global_a']}/{p['global_b']}"
        print(f"{r:>4}  {pair_str:<32} {p['obs']:>4}  {p['z']:>5.2f}  {p['cos_sim']:>5.2f}  {p['novelty']:>7.2f}  {gstr:<12}")


if __name__ == "__main__":
    main()
