#!/usr/bin/env python3
"""
v5: fixes that affect the Names tab specifically.
    - drop proper-noun list entries of length <= 2 at load time. The
      mid-sentence-cap heuristic flagged "i", "mr", "j", etc. as proper,
      which leaked "i suppose", "i wonder", "j j o'molloy"-style fragments
      into the Names tab.
    - tighten passage_merge: require >= 2 shared content tokens, not just 1.
      One-shared was over-aggressive: "stephen dedalus" + "stephen said" +
      "stephen would" all share just {stephen} and were getting absorbed
      into one giant cluster, hiding genuine character bigrams.
    - sort Names tab by COUNT (not score) before the cap. Bloom and Dedalus
      get mentioned hundreds of times but the score formula favors rare
      multi-word strings, so common-character bigrams were being truncated.

Reads:  data/paragraphs.json, data/proper_nouns.txt
Writes: data/phrases_v5.json
"""

import json
import re
import math
import time
from pathlib import Path
from collections import Counter, defaultdict

PROJ = Path("/Users/patrickwilson/Desktop/ulysses_motifs")
PARAS = PROJ / "data/paragraphs.json"
PROPER = PROJ / "data/proper_nouns.txt"
OUT = PROJ / "data/phrases_v5.json"

NGRAM_RANGE = (2, 5)
MIN_COUNT = 3
MIN_LEN_CONTENT = 4
MAX_RARE_FOR_MARKED = 30
KEEP_TOP_PER_CAT = 300        # show this many per tab
KWIC_HALF = 8
KWIC_MAX = 25

import nltk
from nltk.corpus import stopwords as nltk_stop
STOP = set(nltk_stop.words("english"))
STOP |= {"upon", "would", "could", "should", "us", "one", "two", "may", "must",
         "said", "says", "say", "saying", "ye", "thy", "thee", "thou", "shall",
         "let", "go", "going", "come", "came", "go", "now", "then", "well",
         "like", "looked", "looking", "look", "see", "seen", "saw", "made",
         "make", "way", "back", "old", "new", "yes", "no",
         "dont", "don", "didnt", "wont", "ive", "youve", "weve",
         "thing", "things", "much", "many", "very", "more", "most"}

SCAFFOLD = {
    "north", "south", "east", "west", "central", "upper", "lower",
    "great", "little", "old", "new", "high", "low", "main",
    "street", "road", "avenue", "lane", "square", "terrace", "place", "court",
    "row", "hill", "mount", "mountain", "bay", "river", "park", "gardens",
    "bridge", "quay", "strand", "circus", "passage", "pier",
    "theatre", "hospital", "church", "hotel", "college", "school",
    "office", "library", "tavern", "house", "club", "guild", "society",
    "mister", "missus", "lord", "lady", "sir", "earl", "duke", "count", "baron",
    "honourable", "right", "professor", "doctor", "captain", "major", "general",
    "king", "queen", "prince", "princess", "majesty", "highness",
    "father", "brother", "sister", "uncle", "aunt", "reverend",
    "humble", "noble", "worship", "worthy",
}


def tokenize(text):
    text = text.replace("’", "'").replace("‘", "'")
    return re.findall(r"[a-zA-Z][a-zA-Z']*", text)


def main():
    paragraphs = json.load(open(PARAS))
    print(f"loaded {len(paragraphs):,} paragraphs")

    raw_proper = set(open(PROPER).read().split()) if PROPER.exists() else set()
    # Filter out short/abbreviation entries: the mid-sentence capitalization
    # heuristic flags "i" (always-capitalized pronoun) and single-letter
    # initials ("j" from "j j o'molloy") as proper nouns. These caused false
    # positives in the Names tab. len >= 3 is a clean cutoff.
    proper = {p for p in raw_proper if len(p) >= 3}
    print(f"loaded {len(raw_proper):,} proper nouns from disk; kept {len(proper):,} after dropping len<3 entries")

    # tokenize. For full-paragraph display we also need the original text and
    # per-token character spans into that text, so the renderer can highlight
    # the phrase IN PLACE in the original (with punctuation, case, formatting).
    print("\ntokenize ...")
    para_tokens = []
    unigram_count = Counter()
    for p in paragraphs:
        text_norm = p["text"].replace("’", "'").replace("‘", "'")
        token_matches = list(re.finditer(r"[a-zA-Z][a-zA-Z']*", text_norm))
        toks = [m.group(0).lower() for m in token_matches]
        char_spans = [(m.start(), m.end()) for m in token_matches]
        para_tokens.append({
            "idx": p["idx"], "ep": p["episode_num"], "ep_title": p["episode_title"],
            "ep_para": p["ep_para_idx"], "toks": toks,
            "orig_text": p["text"],   # raw original with curly quotes etc.
            "char_spans": char_spans,
        })
        unigram_count.update(toks)
    n_total = sum(unigram_count.values())
    print(f"  {n_total:,} total tokens, {len(unigram_count):,} unique")

    # mine n-grams
    print(f"\nmining n-grams (n={NGRAM_RANGE[0]}..{NGRAM_RANGE[1]}, min count {MIN_COUNT}) ...")
    t0 = time.time()
    ngram_count = Counter()
    ngram_occ = defaultdict(list)
    for n in range(NGRAM_RANGE[0], NGRAM_RANGE[1] + 1):
        for pdata in para_tokens:
            toks = pdata["toks"]
            for i in range(len(toks) - n + 1):
                ng = tuple(toks[i:i + n])
                ngram_count[ng] += 1
                ngram_occ[ng].append((pdata["idx"], i))
    print(f"  {time.time()-t0:.1f}s, {sum(1 for c in ngram_count.values() if c >= MIN_COUNT):,} n-grams with count >= {MIN_COUNT}")

    # categorize
    print("\ncategorizing ...")
    out_phrases = []
    skipped_too_generic = 0
    for ng, cnt in ngram_count.items():
        if cnt < MIN_COUNT: continue
        content_toks = [t for t in ng if t not in STOP and len(t) >= MIN_LEN_CONTENT]
        if not content_toks:
            skipped_too_generic += 1
            continue

        non_stop_lc = [t for t in ng if t not in STOP and len(t) >= 2]
        non_proper_content = [t for t in content_toks if t not in proper]
        proper_count_ns = sum(1 for t in non_stop_lc if t in proper) if non_stop_lc else 0
        genuine_content = [t for t in non_stop_lc if t not in proper and t not in SCAFFOLD]
        proper_tokens_in_phrase = [t for t in ng if t in proper]
        ng_content_counts = Counter(t for t in ng if t not in STOP and len(t) >= MIN_LEN_CONTENT)
        rare_content = [t for t in non_proper_content if unigram_count[t] <= MAX_RARE_FOR_MARKED]

        has_internal_rep = any(c >= 2 for c in ng_content_counts.values())
        is_name_heavy = (
            (len(non_stop_lc) > 0 and proper_count_ns * 3 >= len(non_stop_lc))
            or (len(genuine_content) < 2)
        )

        if has_internal_rep:
            category = "incantation"
        elif is_name_heavy:
            if not proper_tokens_in_phrase:
                # all-scaffold-no-proper edge case (e.g. "the great south") — skip
                continue
            category = "names"
        else:
            if not rare_content:
                # generic phrase, no marked content → skip entirely
                skipped_too_generic += 1
                continue
            category = "motif"

        # lift / score
        observed_p = cnt / n_total
        expected_p = 1.0
        for t in ng:
            expected_p *= unigram_count.get(t, 1) / n_total
        lift = observed_p / max(expected_p, 1e-30)
        log_lift = math.log10(max(lift, 1.0))
        score = log_lift * math.log(cnt + 1)

        out_phrases.append({
            "phrase": list(ng),
            "n": len(ng),
            "count": cnt,
            "lift": lift,
            "log_lift": log_lift,
            "score": score,
            "rare_tokens": rare_content,
            "proper_tokens": proper_tokens_in_phrase,
            "scaffold_tokens": [t for t in non_stop_lc if t in SCAFFOLD],
            "repeated_tokens": [w for w, c in ng_content_counts.items() if c >= 2],
            "category": category,
        })

    print(f"  skipped {skipped_too_generic:,} too-generic phrases")
    cat_counts = Counter(p["category"] for p in out_phrases)
    print(f"  categorized: {dict(cat_counts)}")

    # === per-category processing: subsumption dedup, variation grouping,
    # ===                          passage-bound merging ===
    by_cat = defaultdict(list)
    for ph in out_phrases:
        by_cat[ph["category"]].append(ph)

    def content_set(toks):
        return frozenset(t for t in toks if t not in STOP and len(t) >= MIN_LEN_CONTENT)

    def subsume_dedup(phrases):
        by_tuple = {tuple(p["phrase"]): p for p in phrases}
        drop = set()
        for tup, p in by_tuple.items():
            n = len(tup)
            for k in range(1, NGRAM_RANGE[1] - n + 1):
                for parent_tup, parent_p in by_tuple.items():
                    if len(parent_tup) != n + k: continue
                    if parent_p["count"] != p["count"]: continue
                    if any(parent_tup[i:i+n] == tup for i in range(len(parent_tup) - n + 1)):
                        drop.add(tup)
                        break
                if tup in drop: break
        return [p for p in phrases if tuple(p["phrase"]) not in drop]

    def variation_group(phrases, by_count=False):
        """Merge phrases sharing the same content-word set into one motif group.
           by_count=True picks the highest-count member as canonical (used for
           the Names tab so "leopold bloom" stays primary over "mr leopold
           bloom"). Default picks highest-score (used for motifs)."""
        groups = defaultdict(list)
        for ph in phrases:
            cset = content_set(ph["phrase"])
            if not cset: continue
            groups[cset].append(ph)
        canonical = []
        sort_key = (lambda p: -p["count"]) if by_count else (lambda p: -p["score"])
        for cset, members in groups.items():
            members.sort(key=sort_key)
            head = members[0]
            head["variants"] = [
                {"phrase": m["phrase"], "count": m["count"], "n": m["n"],
                 "score": m["score"], "log_lift": m["log_lift"]}
                for m in members[1:]
            ]
            canonical.append(head)
        return canonical

    def passage_merge(phrases, frag_distance=12):
        """passage-bound fragment merging — only for motif & names tabs."""
        occs_by_phrase = {}
        for ph in phrases:
            occs = list(ngram_occ[tuple(ph["phrase"])])
            for v in ph.get("variants", []):
                occs.extend(ngram_occ[tuple(v["phrase"])])
            occs_by_phrase[id(ph)] = occs

        def shares_content(a, b):
            # require >= 2 shared content tokens, not just 1. With only one
            # shared token, character bigrams like "stephen dedalus" got
            # absorbed into "stephen [stopword]" clusters via passage_merge.
            ac = {t for t in a["phrase"] if t not in STOP and len(t) >= MIN_LEN_CONTENT}
            bc = {t for t in b["phrase"] if t not in STOP and len(t) >= MIN_LEN_CONTENT}
            return len(ac & bc) >= 2

        def co_located(a, b):
            occs_a = occs_by_phrase[id(a)]
            occs_b = occs_by_phrase[id(b)]
            b_by_para = defaultdict(list)
            for pidx, pos in occs_b:
                b_by_para[pidx].append(pos)
            for pidx, pos_a in occs_a:
                if pidx not in b_by_para: return False
                if not any(abs(pos_a - pos_b) <= frag_distance for pos_b in b_by_para[pidx]):
                    return False
            return True

        parent = {id(ph): id(ph) for ph in phrases}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry: parent[rx] = ry

        for i, ph_a in enumerate(phrases):
            for ph_b in phrases[i+1:]:
                paras_a = {p for p, _ in occs_by_phrase[id(ph_a)]}
                paras_b = {p for p, _ in occs_by_phrase[id(ph_b)]}
                if not (paras_a & paras_b): continue
                if not shares_content(ph_a, ph_b): continue
                if co_located(ph_a, ph_b) or co_located(ph_b, ph_a):
                    union(id(ph_a), id(ph_b))

        clusters = defaultdict(list)
        for ph in phrases:
            clusters[find(id(ph))].append(ph)
        merged = []
        for root, members in clusters.items():
            members.sort(key=lambda p: -p["score"])
            head = members[0]
            head_variants = head.get("variants", [])
            for m in members[1:]:
                head_variants.append({
                    "phrase": m["phrase"], "count": m["count"], "n": m["n"],
                    "score": m["score"], "log_lift": m["log_lift"],
                    "co_located": True,
                })
                for v in m.get("variants", []):
                    head_variants.append({**v, "co_located": True})
            head["variants"] = head_variants
            merged.append(head)
        return merged

    print("\nper-category processing ...")
    for cat in list(by_cat.keys()):
        before = len(by_cat[cat])
        by_cat[cat] = subsume_dedup(by_cat[cat])
        # for names, pick canonical by count so "leopold bloom" wins over
        # "mr leopold bloom"; for other tabs, pick by score
        by_cat[cat] = variation_group(by_cat[cat], by_count=(cat == "names"))
        if cat in ("motif", "names"):
            by_cat[cat] = passage_merge(by_cat[cat])
        print(f"  {cat}: {before} -> {len(by_cat[cat])}")

    # post-merge: any phrase (motif OR names) whose entire occurrence list is
    # in one paragraph gets reclassified to incantation. These are intra-passage
    # chants, not threading motifs/recurring names. Catches the Oxen invocation
    # ("one horhorn quickening and wombfruit") even when "horhorn" is flagged
    # as a proper-noun-like coinage.
    print("\nreclassifying single-paragraph groups -> incantation ...")
    moved = 0
    for source_cat in ("motif", "names"):
        keep, moved_here = [], []
        for ph in by_cat[source_cat]:
            all_paras = set()
            for pidx, _ in ngram_occ[tuple(ph["phrase"])]:
                all_paras.add(pidx)
            for v in ph.get("variants", []):
                for pidx, _ in ngram_occ[tuple(v["phrase"])]:
                    all_paras.add(pidx)
            if len(all_paras) >= 2:
                keep.append(ph)
            else:
                ph["category"] = "incantation"
                moved_here.append(ph)
        by_cat[source_cat] = keep
        by_cat["incantation"].extend(moved_here)
        moved += len(moved_here)
        print(f"  {source_cat} -> incantation: {len(moved_here)}")
    print(f"  total moved: {moved}")

    # rank + truncate per category. Names tab uses COUNT as the primary key
    # (most-mentioned characters/places first); other tabs use score.
    for cat in ("motif", "names", "incantation"):
        if cat == "names":
            by_cat[cat].sort(key=lambda p: (-p["count"], -p["score"]))
        else:
            by_cat[cat].sort(key=lambda p: -p["score"])
        by_cat[cat] = by_cat[cat][:KEEP_TOP_PER_CAT]

    # build KWIC + episode counts (no PWM in v4) for every kept phrase
    print(f"\nbuilding KWIC + episode counts for {sum(len(by_cat[c]) for c in by_cat)} kept phrases ...")
    para_by_idx = {p["idx"]: p for p in para_tokens}

    referenced_paras = set()

    def build_kwic_and_episodes(ph):
        # Collect all (pidx, pos, n) hits from canonical + variants
        hits = []
        canon_tup = tuple(ph["phrase"])
        for pidx, pos in ngram_occ[canon_tup]:
            hits.append((pidx, pos, ph["n"]))
        for v in ph.get("variants", []):
            v_tup = tuple(v["phrase"])
            for pidx, pos in ngram_occ[v_tup]:
                hits.append((pidx, pos, v["n"]))
        # dedupe (pidx, pos, n) — same exact hit shouldn't be counted twice
        hits = list({(p, i, n): None for p, i, n in hits}.keys())

        # episode counts (per actual hit, NOT per paragraph — a paragraph
        # with 3 hits counts as 3)
        ep_counts = Counter()
        for pidx, _, _ in hits:
            ep_counts[para_by_idx[pidx]["ep"]] += 1

        # group hits by paragraph: one KWIC entry per paragraph, with all hit
        # char-spans merged so the renderer can highlight every motif span
        # in the same passage at once
        para_to_spans = defaultdict(list)
        for pidx, pos, n in hits:
            pdata = para_by_idx[pidx]
            char_start = pdata["char_spans"][pos][0]
            char_end = pdata["char_spans"][pos + n - 1][1]
            para_to_spans[pidx].append((char_start, char_end))

        # merge overlapping spans within each paragraph
        kwics = []
        for pidx, spans in para_to_spans.items():
            spans.sort()
            merged = []
            for s, e in spans:
                if merged and s <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            pdata = para_by_idx[pidx]
            kwics.append({
                "para_idx": pidx,
                "ep_num": pdata["ep"],
                "ep_title": pdata["ep_title"],
                "ep_para_idx": pdata["ep_para"],
                "hits": merged,
            })
            referenced_paras.add(pidx)

        # cap at KWIC_MAX paragraphs (keep the ones with the most hits per
        # paragraph first, so dense passages aren't truncated arbitrarily)
        kwics.sort(key=lambda k: -len(k["hits"]))
        kwics = kwics[:KWIC_MAX]

        ph["kwic"] = kwics
        ph["kwic_total"] = len(hits)              # total occurrence count
        ph["kwic_n_paras"] = len(para_to_spans)   # number of distinct paragraphs
        ph["episode_counts"] = {str(e): ep_counts[e] for e in range(1, 19)}

    for cat, phrases in by_cat.items():
        for ph in phrases:
            build_kwic_and_episodes(ph)

    # Paragraphs lookup table: only paragraphs referenced by any kept phrase's
    # KWIC entries (keeps JSON small)
    print(f"  {len(referenced_paras):,} paragraphs referenced; building lookup table ...")
    paragraphs_lookup = {}
    for pidx in referenced_paras:
        pdata = para_by_idx[pidx]
        paragraphs_lookup[str(pidx)] = {
            "text": pdata["orig_text"],
            "ep": pdata["ep"],
            "ep_title": pdata["ep_title"],
            "ep_para": pdata["ep_para"],
        }

    out = {
        "params": {
            "version": "v5",
            "ngram_range": list(NGRAM_RANGE),
            "min_count": MIN_COUNT,
            "max_rare_for_marked": MAX_RARE_FOR_MARKED,
            "keep_top_per_cat": KEEP_TOP_PER_CAT,
            "score_formula": "log10(lift) * log(count + 1)",
            "categories": {c: len(by_cat[c]) for c in ("motif", "names", "incantation")},
        },
        "categories": {
            "motif": by_cat["motif"],
            "names": by_cat["names"],
            "incantation": by_cat["incantation"],
        },
        "paragraphs": paragraphs_lookup,
    }
    json.dump(out, open(OUT, "w"))
    print(f"\n  -> {OUT}  ({OUT.stat().st_size/1e6:.2f} MB)")

    print(f"\n=== top 12 in each category ===")
    for cat in ("motif", "names", "incantation"):
        print(f"\n--- {cat.upper()} ({len(by_cat[cat])}) ---")
        for r, ph in enumerate(by_cat[cat][:12], 1):
            ph_str = " ".join(ph["phrase"])
            if len(ph_str) > 50: ph_str = ph_str[:48] + ".."
            print(f"  {r:>3}  {ph_str:<52} count={ph['count']:>3}  score={ph['score']:.2f}")


if __name__ == "__main__":
    main()
