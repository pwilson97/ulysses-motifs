#!/usr/bin/env python3
"""
v8 phrase atlas: v7 + reads the v5 data (Names tab: filtered "i"-pronoun
false positives, tighter passage-merge, sorted by count, canonical-by-count
in variation grouping). Names tab default sort dropdown is now "count".

Reads:  data/phrases_v5.json
Writes: output/phrase_atlas_v8.html
"""

import json
import re
import html
from pathlib import Path

PROJ = Path("/Users/patrickwilson/Desktop/ulysses_motifs")
DATA = PROJ / "data/phrases_v5.json"
OUT = PROJ / "output/phrase_atlas_v8.html"

SNIPPET_BEFORE = 250    # chars to show before first hit (rounded to word boundary)
SNIPPET_AFTER = 250     # chars to show after last hit

REPO_URL = "https://github.com/pwilson97/ulysses-motifs"
LIVE_URL = "https://pwilson97.github.io/ulysses-motifs/"
PAGE_DESC = "An atlas of recurring phrases in James Joyce's Ulysses, sorted into threading motifs (met him pike hoses, foot and mouth disease), recurring named references (the honourable mrs mervyn talboys, in lombard street west), and incantations or single-passage chants (one horhorn quickening and wombfruit, my tooraloom tooraloom)."

EP_SHORT = {
    1: "Telem", 2: "Nestor", 3: "Proteus", 4: "Calyp", 5: "Lotus",
    6: "Hades", 7: "Aeolus", 8: "Lestry", 9: "Scylla", 10: "Wander",
    11: "Sirens", 12: "Cyclop", 13: "Nausic", 14: "Oxen", 15: "Circe",
    16: "Eumae", 17: "Ithaca", 18: "Penel",
}
EP_FULL = {
    1: "Telemachus", 2: "Nestor", 3: "Proteus", 4: "Calypso", 5: "Lotus Eaters",
    6: "Hades", 7: "Aeolus", 8: "Lestrygonians", 9: "Scylla and Charybdis",
    10: "Wandering Rocks", 11: "Sirens", 12: "Cyclops", 13: "Nausicaa",
    14: "Oxen of the Sun", 15: "Circe", 16: "Eumaeus", 17: "Ithaca",
    18: "Penelope",
}

CATEGORY_META = {
    "motif": {
        "label": "Motifs",
        "marked_field": "rare_tokens",
        "marked_header": "marked tokens",
        "marked_help": "rare content tokens (global count ≤ 30)",
    },
    "names": {
        "label": "Names & places",
        "marked_field": "proper_tokens",
        "marked_header": "names / scaffold",
        "marked_help": "proper-noun tokens in the phrase",
    },
    "incantation": {
        "label": "Incantations",
        "marked_field": "repeated_tokens",
        "marked_header": "repeated tokens",
        "marked_help": "tokens that appear more than once inside the phrase",
    },
}


def episode_heatmap(ep_counts):
    if not ep_counts: return ""
    max_c = max(ep_counts.values()) if ep_counts else 1
    if max_c == 0: max_c = 1
    cells = []
    cell_w, cell_h, gap = 11, 14, 1
    for ep in range(1, 19):
        c = ep_counts.get(str(ep), 0)
        if c == 0:
            fill = "#e8f1ec"
        else:
            t = c / max_c
            r = int(232 + (24 - 232) * t)
            g = int(241 + (110 - 241) * t)
            b = int(236 + (80 - 236) * t)
            fill = f"rgb({r},{g},{b})"
        x = (ep - 1) * (cell_w + gap)
        title = f"Ep {ep:02d} {EP_FULL.get(ep, '?')}: {c}×" if c else f"Ep {ep:02d} {EP_FULL.get(ep, '?')}: 0"
        cells.append(f'<rect x="{x}" y="0" width="{cell_w}" height="{cell_h}" fill="{fill}" rx="1"><title>{html.escape(title)}</title></rect>')
        num_color = "#888" if c == 0 else ("#fff" if c / max_c > 0.5 else "#666")
        cells.append(f'<text x="{x + cell_w/2:.1f}" y="{cell_h - 4:.0f}" font-size="8" fill="{num_color}" text-anchor="middle" font-family="-apple-system,sans-serif" pointer-events="none">{ep}</text>')
    width = 18 * (cell_w + gap) - gap
    return f'<svg width="{width}" height="{cell_h}" xmlns="http://www.w3.org/2000/svg">{"".join(cells)}</svg>'


def render_passage_html(text, hits):
    """Render a paragraph snippet:
       - Window: ~SNIPPET_BEFORE chars before the first hit, ~SNIPPET_AFTER
         after the last hit, rounded to word boundaries. Ellipsis prefix/suffix
         if the snippet doesn't span the full paragraph.
       - All hit spans highlighted (multiple per snippet supported).
       - Underscore italics (`_text_` Project Gutenberg markup) rendered as <em>.
    """
    if not hits: return html.escape(text)
    first_start = min(s for s, _ in hits)
    last_end = max(e for _, e in hits)

    win_start = max(0, first_start - SNIPPET_BEFORE)
    win_end = min(len(text), last_end + SNIPPET_AFTER)

    # round to word boundary
    if win_start > 0:
        m = re.search(r"\s", text[win_start:])
        if m:
            win_start = win_start + m.end()
    if win_end < len(text):
        m = re.search(r"\s\S*$", text[:win_end])
        if m:
            win_end = m.start()

    leading_ellipsis = win_start > 0
    trailing_ellipsis = win_end < len(text)

    # Build snippet string with hit markers, then escape carefully so escaping
    # doesn't munge our marker tags
    OPEN = "\x00HIT_OPEN\x00"
    CLOSE = "\x00HIT_CLOSE\x00"
    snippet = text[win_start:win_end]
    local_hits = sorted(
        [(max(0, s - win_start), min(len(snippet), e - win_start))
         for s, e in hits if e > win_start and s < win_end],
        reverse=True
    )
    for s, e in local_hits:
        if s >= e: continue
        snippet = snippet[:s] + OPEN + snippet[s:e] + CLOSE + snippet[e:]

    esc = html.escape(snippet)
    esc = esc.replace(OPEN, '<span class="hit">').replace(CLOSE, '</span>')
    # Project Gutenberg italic markup: _text_  ->  <em>text</em>
    esc = re.sub(r"(?<![A-Za-z0-9])_([^_]{1,400}?)_(?![A-Za-z0-9])",
                 r"<em>\1</em>", esc)

    prefix = "… " if leading_ellipsis else ""
    suffix = " …" if trailing_ellipsis else ""
    return prefix + esc + suffix


def kwic_html(kwic_list, paragraphs_lookup):
    rows = []
    for k in kwic_list:
        para = paragraphs_lookup.get(str(k["para_idx"]))
        if not para: continue
        text = para["text"]
        passage = render_passage_html(text, k["hits"])
        ep_label = EP_SHORT.get(k["ep_num"], str(k["ep_num"]))
        n_hits = len(k["hits"])
        hits_label = "" if n_hits == 1 else f" · {n_hits} hits in this paragraph"
        rows.append(f'''<div class="kw">
          <div class="kw-loc">Ep {k["ep_num"]:02d} {ep_label} · para {k["ep_para_idx"]}{hits_label}</div>
          <div class="kw-text">{passage}</div>
        </div>''')
    return "\n".join(rows)


def render_phrase_row(ph, rank, marked_field, paragraphs_lookup):
    phrase_str = " ".join(ph["phrase"])
    safe_id = "ph-" + ph["category"] + "-" + "-".join(ph["phrase"])[:80].replace("'", "")
    marked = ph.get(marked_field, []) or []
    marked_chip = ""
    if marked:
        marked_chip = '<span class="rare-chip">' + ", ".join(marked) + '</span>'
    variants_html = ""
    if ph.get("variants"):
        variant_lines = []
        for v in ph["variants"]:
            variant_lines.append(f'<span class="variant-item"><span class="variant-text">{html.escape(" ".join(v["phrase"]))}</span> <span class="variant-count">×{v["count"]}</span></span>')
        variants_html = '<div class="variants"><span class="variants-label">also appears as:</span> ' + " ".join(variant_lines) + '</div>'
    heatmap = episode_heatmap(ph["episode_counts"])
    n_paras = ph.get("kwic_n_paras", len(ph["kwic"]))
    showing_label = ""
    if n_paras > len(ph["kwic"]):
        showing_label = f' (showing {len(ph["kwic"])})'
    return f'''<tr class="row" data-text="{html.escape(phrase_str)}" id="{safe_id}">
      <td class="r-rank">{rank}</td>
      <td class="r-phrase">
        <div class="ph-line"><span class="ph-text">{html.escape(phrase_str)}</span></div>
        {variants_html}
      </td>
      <td class="r-num">{ph["count"]}</td>
      <td class="r-num r-n">{ph["n"]}</td>
      <td class="r-rare">{marked_chip}</td>
      <td class="r-heat">{heatmap}</td>
    </tr>
    <tr class="detail" style="display:none;">
      <td colspan="6">
        <div class="d-inner">
          <div class="d-h">{ph["kwic_total"]} occurrence{"" if ph["kwic_total"]==1 else "s"} of <strong>{html.escape(phrase_str)}</strong> across {n_paras} paragraph{"" if n_paras==1 else "s"}{showing_label}</div>
          <div class="kwic-block">{kwic_html(ph["kwic"], paragraphs_lookup)}</div>
          <a class="permalink" href="#{safe_id}">copy permalink</a>
        </div>
      </td>
    </tr>'''


def render_pane(cat_key, phrases, paragraphs_lookup):
    meta = CATEGORY_META[cat_key]
    rows = "\n".join(render_phrase_row(ph, i + 1, meta["marked_field"], paragraphs_lookup) for i, ph in enumerate(phrases))
    # Names tab is sorted by count (most-mentioned characters first); other
    # tabs sort by score (repetition × surprise). Match the dropdown default
    # to whatever the underlying data is sorted on.
    score_default = "selected" if cat_key != "names" else ""
    count_default = "selected" if cat_key == "names" else ""
    return f'''<div class="pane" data-cat="{cat_key}">
  <div class="controls">
    <input type="text" class="search" placeholder="filter">
    <select class="sort">
      <option value="score" {score_default}>sort: score</option>
      <option value="count" {count_default}>sort: count</option>
      <option value="n">sort: phrase length</option>
    </select>
    <span class="stat">{len(phrases)} phrases</span>
  </div>
  <table>
    <thead><tr>
      <th>#</th><th>phrase</th><th>count</th><th>n</th>
      <th title="{meta['marked_help']}">{meta['marked_header']}</th>
      <th>episodes</th>
    </tr></thead>
    <tbody class="rows">{rows}</tbody>
  </table>
</div>'''


def render(data):
    motif = data["categories"]["motif"]
    names = data["categories"]["names"]
    incant = data["categories"]["incantation"]
    paragraphs_lookup = data.get("paragraphs", {})

    favicon_svg = ('<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 32 32%22>'
                   '<circle cx=%2212%22 cy=%2216%22 r=%228%22 fill=%22%231f8062%22/>'
                   '<circle cx=%2220%22 cy=%2216%22 r=%228%22 fill=%22%234d9d7c%22/></svg>')

    pane_motif = render_pane("motif", motif, paragraphs_lookup)
    pane_names = render_pane("names", names, paragraphs_lookup)
    pane_incant = render_pane("incantation", incant, paragraphs_lookup)

    return f'''<!DOCTYPE html>
<html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ulysses · Phrase Atlas</title>
<meta name="description" content="{PAGE_DESC}">
<meta property="og:title" content="Ulysses · Phrase Atlas">
<meta property="og:description" content="{PAGE_DESC}">
<meta property="og:type" content="website">
<meta property="og:url" content="{LIVE_URL}">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="Ulysses · Phrase Atlas">
<meta name="twitter:description" content="{PAGE_DESC}">
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,{favicon_svg}">
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: Georgia, 'Times New Roman', serif; max-width: 1280px;
         margin: 24px auto; padding: 0 24px; color: #222; line-height: 1.5;
         background: #f3faf5; }}
  h1 {{ font-family: -apple-system, sans-serif; font-size: 22px; margin: 0 0 12px; }}
  .intro {{ font-family: -apple-system, sans-serif; font-size: 13px;
            color: #444; line-height: 1.55; margin: 0 0 18px; max-width: 980px; }}
  .intro p {{ margin: 0 0 8px; }}
  .intro em {{ font-style: italic; }}
  .intro strong {{ color: #1f6e51; }}
  .intro code {{ background: #dbeee3; padding: 1px 5px; border-radius: 2px;
                 font-size: 12px; font-family: ui-monospace, Menlo, monospace; }}

  .tabs {{ display: flex; gap: 0; border-bottom: 2px solid #ddd; margin: 18px 0 0; }}
  .tab {{ font-family: -apple-system, sans-serif; font-size: 14px;
          padding: 10px 20px; border: none; background: transparent;
          color: #777; cursor: pointer; border-bottom: 2px solid transparent;
          margin-bottom: -2px; font-weight: 500; }}
  .tab:hover {{ color: #333; }}
  .tab.active {{ color: #1f6e51; border-bottom-color: #1f6e51; }}
  .tab-count {{ font-size: 11px; color: #aaa; margin-left: 6px; }}
  .tab.active .tab-count {{ color: #1f6e51; }}
  .pane {{ display: none; }}
  .pane.active {{ display: block; }}

  .controls {{ background: #f3faf5; padding: 10px 0;
              border-bottom: 1px solid #c8ddd0;
              display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
              margin-top: 12px; }}
  .controls input, .controls select {{ font-family: -apple-system, sans-serif;
              font-size: 13px; padding: 5px 8px; border: 1px solid #ccc;
              border-radius: 3px; background: white; }}
  .controls input[type=text] {{ width: 240px; }}
  .controls .stat {{ font-family: -apple-system, sans-serif; font-size: 12px;
              color: #888; margin-left: auto; }}

  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; background: white; }}
  th {{ font-family: -apple-system, sans-serif; font-size: 11px;
        text-transform: uppercase; color: #888; text-align: left;
        padding: 8px 10px; border-bottom: 2px solid #ddd;
        background: #f3faf5; position: sticky; top: 0; z-index: 5; }}
  td {{ padding: 10px; border-bottom: 1px solid #eee; vertical-align: middle; }}
  tr.row {{ cursor: pointer; transition: background 80ms; }}
  tr.row:hover {{ background: #eaf5ee; }}
  tr.row.active {{ background: #d2ebdb; }}
  tr.row.flash {{ background: #7dd2a7; transition: background 1.4s ease-out; }}
  tr.row.hidden {{ display: none; }}

  .r-rank {{ font-family: -apple-system, sans-serif; font-size: 11px;
            color: #aaa; width: 30px; text-align: right; vertical-align: top;
            padding-top: 13px; }}
  .r-phrase {{ min-width: 320px; }}
  .ph-line {{ font-size: 16px; line-height: 1.3; }}
  .ph-text {{ color: #114a37; font-weight: 600; }}
  .variants {{ font-family: -apple-system, sans-serif; font-size: 11px;
              color: #888; margin-top: 4px; }}
  .variants-label {{ font-style: italic; color: #aaa; margin-right: 4px; }}
  .variant-item {{ display: inline-block; background: #dbeee3; padding: 1px 6px;
                  border-radius: 2px; margin-right: 4px; color: #555; }}
  .variant-count {{ color: #1f6e51; font-weight: 600; margin-left: 2px; }}
  .r-num {{ font-family: ui-monospace, Menlo, monospace; font-size: 12px;
           text-align: right; color: #333; width: 60px; vertical-align: top;
           padding-top: 13px; }}
  .r-n {{ color: #888; width: 36px; }}
  .r-rare {{ font-family: -apple-system, sans-serif; font-size: 11px;
            color: #2a5944; max-width: 180px; vertical-align: top;
            padding-top: 11px; }}
  .rare-chip {{ background: #dbeee3; padding: 1px 5px; border-radius: 2px; }}
  .r-heat {{ width: 230px; vertical-align: top; padding-top: 11px; }}
  .r-heat svg {{ display: block; }}

  tr.detail td {{ padding: 0; background: #eef7f1; }}
  .d-inner {{ padding: 14px 22px 18px; }}
  .d-h {{ font-family: -apple-system, sans-serif; font-size: 11px;
         color: #888; text-transform: uppercase; letter-spacing: 0.05em;
         margin-bottom: 10px; }}
  .kwic-block {{ font-size: 14px; max-width: 1100px; }}
  .kw {{ padding: 10px 14px; margin: 6px 0; background: white;
        border-left: 3px solid #bfd9c8; border-radius: 0 4px 4px 0; }}
  .kw-loc {{ font-family: -apple-system, sans-serif; font-size: 10px;
            color: #999; margin-bottom: 6px; text-transform: uppercase;
            letter-spacing: 0.04em; }}
  .kw-text {{ color: #222; line-height: 1.65; font-size: 14px;
             white-space: pre-wrap; }}
  .kw .hit {{ background: #7dd2a7; padding: 1px 4px; border-radius: 2px;
             font-weight: 600; color: #1a4f3c; }}

  /* per-phrase PWM (flanking-word logo) */
  .pwm-block {{ background: white; border: 1px solid #c8ddd0; border-radius: 4px;
                padding: 14px 16px; margin-bottom: 18px; overflow-x: auto; }}
  .pwm-block .d-h {{ margin-bottom: 12px; }}
  .pwmgrid {{ display: flex; gap: 0; min-width: 900px; align-items: stretch;
              border-bottom: 1px solid #ececec; padding-bottom: 6px; }}
  .pwmcol {{ flex: 1; min-width: 50px; display: flex; flex-direction: column;
            align-items: center; padding: 4px 4px;
            border-left: 1px solid #f4f0e6; }}
  .pwmcol:first-child {{ border-left: none; }}
  .pwmcol-anchor {{ background: #dff0e6; border-radius: 3px;
                   border-left: 1px solid transparent; min-width: 110px;
                   flex: 1.5; }}
  .pwmlbl {{ font-size: 9px; color: #aaa; font-family: ui-monospace, Menlo, monospace;
            margin-bottom: 6px; }}
  .pwmcol-anchor .pwmlbl {{ color: #1f6e51; font-weight: 600; }}
  .pwmstack {{ display: flex; flex-direction: column-reverse; align-items: center;
               gap: 2px; min-height: 28px; }}
  .pwmw {{ display: block; line-height: 1.1; padding: 1px 2px; color: #333;
           cursor: help; font-family: Georgia, serif; white-space: nowrap;
           max-width: 100%; }}
  .pwmw-anchor {{ color: #1f6e51; font-weight: 600; font-size: 13px !important; }}
  .pwm-legend {{ font-family: -apple-system, sans-serif; font-size: 10px;
                color: #888; margin-top: 8px; }}
  .permalink {{ display: inline-block; margin-top: 12px;
                font-family: -apple-system, sans-serif; font-size: 11px;
                color: #aaa; text-decoration: none; }}
  .permalink:hover {{ color: #1f6e51; text-decoration: underline; }}

  footer {{ margin-top: 40px; padding: 16px 0; border-top: 1px solid #c8ddd0;
           font-family: -apple-system, sans-serif; font-size: 11px; color: #888; }}
  footer a {{ color: #888; }}
</style>
</head><body>

<h1>Ulysses · Phrase Atlas</h1>

<div class="intro">
  <p>Recurring multi-word phrases in James Joyce's <em>Ulysses</em> (1922), sorted into three categories. <strong>Motifs</strong> are the threading recurrences (Bloom's <em>met him pike hoses</em>, Mr Deasy's <em>foot and mouth disease</em>, the strange phrases that get stuck in characters' heads and come back). <strong>Names &amp; places</strong> are the recurring character intros and place strings (<em>j j o'molloy</em>, <em>in lombard street west</em>, <em>the honourable mrs mervyn talboys</em>). <strong>Incantations</strong> are passage-bound chants and rhythmic repetitions (<em>my tooraloom tooraloom tooraloom</em>, <em>one horhorn quickening and wombfruit</em>).</p>
  <p>Phrases are ranked by <strong>repetition × surprise</strong>: the count multiplied by how much more often the phrase appears than its individual words alone would predict. The score is <code>log<sub>10</sub>(lift) × log(count + 1)</code>: a phrase needs both repetition and statistical specificity to rank near the top. Click any row for every occurrence in context. The bar of squares on the right is an episode heatmap (18 cells, one per chapter): darker mint means more occurrences in that episode.</p>
</div>

<div class="tabs">
  <button class="tab active" data-pane="motif">Motifs <span class="tab-count">{len(motif)}</span></button>
  <button class="tab" data-pane="names">Names &amp; places <span class="tab-count">{len(names)}</span></button>
  <button class="tab" data-pane="incantation">Incantations <span class="tab-count">{len(incant)}</span></button>
</div>

{pane_motif}
{pane_names}
{pane_incant}

<footer>
  <p>Phrases of length 2–5 tokens, repeating ≥ 3 times. Score = log10(lift) × log(count + 1). Variant orderings collapsed into one motif (the canonical with all variants listed). Categorization rules: <em>incantation</em> if the phrase has a content token repeated within it OR if all occurrences are in a single paragraph; <em>names &amp; places</em> if ≥ 1/3 of non-stopword tokens are proper nouns or scaffold (street, theatre, lord, earl, etc.); <em>motif</em> otherwise. Apostrophes normalized so contractions and possessives stay intact. Source: Project Gutenberg ebook 4300. <a href="{REPO_URL}">source on GitHub</a>.</p>
</footer>

<script>
(function() {{
  // tab switching: hide all panes, show the active one
  document.querySelector('.pane[data-cat=motif]').classList.add('active');
  document.querySelectorAll('.tab').forEach(t => {{
    t.addEventListener('click', () => {{
      document.querySelectorAll('.tab').forEach(x => x.classList.remove('active'));
      document.querySelectorAll('.pane').forEach(x => x.classList.remove('active'));
      t.classList.add('active');
      document.querySelector('.pane[data-cat=' + t.dataset.pane + ']').classList.add('active');
    }});
  }});

  // wire each pane's controls + table
  document.querySelectorAll('.pane').forEach(pane => {{
    const tbody = pane.querySelector('.rows');
    const rows = Array.from(tbody.querySelectorAll('tr.row'));
    const details = Array.from(tbody.querySelectorAll('tr.detail'));
    const search = pane.querySelector('.search');
    const sortSel = pane.querySelector('.sort');
    const stat = pane.querySelector('.stat');
    const total = rows.length;
    const baseStat = stat.textContent;

    function applyFilter() {{
      const q = search.value.trim().toLowerCase();
      let visible = 0;
      rows.forEach((r, i) => {{
        const text = r.dataset.text.toLowerCase();
        const show = !q || text.includes(q);
        r.classList.toggle('hidden', !show);
        details[i].style.display = show && r.classList.contains('expanded') ? '' : 'none';
        if (show) visible++;
      }});
      stat.textContent = q ? `${{visible}} / ${{total}}` : baseStat;
    }}
    search.addEventListener('input', applyFilter);

    sortSel.addEventListener('change', () => {{
      const key = sortSel.value;
      const items = rows.map((r, i) => {{
        const cells = r.querySelectorAll('.r-num');
        const cnt = parseFloat(cells[0].textContent);
        const n = parseFloat(cells[1].textContent);
        let v;
        if (key === 'count') v = cnt;
        else if (key === 'n') v = n;
        else v = -i;  // score = original order (already sorted high-to-low)
        return {{r, d: details[i], v, idx: i}};
      }});
      if (key === 'score') {{
        items.sort((a, b) => a.idx - b.idx);
      }} else {{
        items.sort((a, b) => b.v - a.v);
      }}
      items.forEach(({{r, d}}) => {{ tbody.appendChild(r); tbody.appendChild(d); }});
    }});

    rows.forEach((r, i) => {{
      r.addEventListener('click', e => {{
        if (e.target.tagName === 'A') return;
        const expanded = r.classList.toggle('expanded');
        r.classList.toggle('active', expanded);
        details[i].style.display = expanded ? '' : 'none';
      }});
    }});
  }});

  // permalinks
  document.querySelectorAll('.permalink').forEach(a => {{
    a.addEventListener('click', e => {{
      e.preventDefault();
      const url = location.origin + location.pathname + a.getAttribute('href');
      navigator.clipboard.writeText(url).then(() => {{
        const t = a.textContent;
        a.textContent = '✓ copied';
        setTimeout(() => {{ a.textContent = t; }}, 1500);
      }});
    }});
  }});

  // open via URL anchor (works across tabs)
  if (location.hash.startsWith('#ph-')) {{
    const target = document.getElementById(location.hash.slice(1));
    if (target) {{
      const pane = target.closest('.pane');
      if (pane) {{
        const cat = pane.dataset.cat;
        document.querySelectorAll('.tab').forEach(x => x.classList.remove('active'));
        document.querySelectorAll('.pane').forEach(x => x.classList.remove('active'));
        document.querySelector('.tab[data-pane=' + cat + ']').classList.add('active');
        pane.classList.add('active');
        target.classList.add('expanded', 'active');
        const idx = Array.from(pane.querySelectorAll('tr.row')).indexOf(target);
        if (idx >= 0) pane.querySelectorAll('tr.detail')[idx].style.display = '';
        setTimeout(() => target.scrollIntoView({{block:'center'}}), 100);
      }}
    }}
  }}
}})();
</script>
</body></html>
'''


def main():
    data = json.load(open(DATA))
    counts = {c: len(data["categories"][c]) for c in ("motif", "names", "incantation")}
    print(f"loaded categories: {counts}")
    h = render(data)
    OUT.write_text(h)
    print(f"  -> {OUT}  ({OUT.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
