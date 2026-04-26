# Ulysses · Phrase Atlas

An atlas of recurring multi-word phrases in James Joyce's *Ulysses* (1922), mined from the text. Three tabs:

- **Motifs**: phrases that thread the book. Bloom's *met him pike hoses*, Mr Deasy's *foot and mouth disease*, the strange phrases that get stuck in characters' heads and come back across episodes.
- **Names & places**: recurring character intros and place strings. *J J O'Molloy*, *in Lombard Street West*, *the honourable Mrs Mervyn Talboys*.
- **Incantations**: passage-bound chants and rhythmic repetitions. *One Horhorn, quickening and wombfruit*, *my tooraloom tooraloom tooraloom*.

[**Live tool →**](https://pwilson97.github.io/ulysses-motifs/)

## What you'll see

Click any phrase. The detail view shows every paragraph it appears in, with the phrase highlighted in place, in the original text with proper punctuation and italics. The 18-cell sparkline on the right is an episode heatmap: which Joyce chapters this motif lives in. Some cluster in one episode (Sirens nonsense, Oxen of the Sun chants); others thread the whole book (Bloom's recurring inner refrains).

## Real examples

**`met him pike hoses`** appears 7 times across 5 different episodes. It's Bloom mishearing his wife Molly's pronunciation of "metempsychosis" (the transmigration of souls). The mishearing becomes a Bloomian leitmotif: every time he tries to remember the word, this phrase comes back instead.

**`foot and mouth disease`** appears 7 times across 4 episodes. Mr Deasy, the schoolmaster in Nestor (Episode 2), is obsessed with a letter he's writing about cattle disease. Bloom can't shake the phrase for the rest of the day.

**`what perfume does your wife use`** is from a flirty letter Bloom receives from Martha Clifford under the pseudonym Henry Flower. The phrase recurs as Bloom turns it over in his head across several episodes.

**`three pounds thirteen and six`** is the price of a contract Bloom keeps half-remembering. The recurrence captures something Joyce-readers know well: Bloom's mind returns to the same fixed quantities, names, and overheard fragments throughout the day.

**`one horhorn quickening and wombfruit`** is from the Oxen of the Sun chapter, where Joyce parodies the historical evolution of English prose. The chant mocks invocations to a fertility god. It appears 3 times, but all three are inside one continuous invocation passage, which is why it lands in the **Incantations** tab rather than Motifs.

**`mr bloom`** is the most-mentioned named entity in the book (136 occurrences). The Names & places tab is sorted by raw count, so the recurring characters Joyce names most often (*mr bloom*, *father conmee*, *buck mulligan*, *martin cunningham*, *mr dedalus*) sit at the top, with rarer-but-statistically-stranger character strings (*the honourable Mrs Mervyn Talboys*, *william humble earl of dudley*, *boyle o'connor fitzmaurice tisdall farrell*) deeper in the list.

## How phrases are ranked

Each phrase gets a score that combines two things: **count** (how many times it appears) and **lift** (how surprising the phrase is statistically).

**Lift** is a standard data-mining measure of association. It compares how often a phrase actually appears against how often you'd expect it to appear if its component words were thrown into the text at random:

```
lift = P(phrase appearing as an n-gram)
       ─────────────────────────────────────────────────────
       P(word_1) × P(word_2) × ... × P(word_n)
```

A common phrase like *and the* has lift near 1: it appears about as often as random word-tossing would predict, given how common "and" and "the" each are. A Joyce-coined string like *met him pike hoses* has lift around 10^10: each component word is uncommon, the four words have no statistical reason to co-occur in normal English, so even 7 occurrences are wildly more than expected.

The final score is `log10(lift) × log(count + 1)`. A phrase needs both repetition (high count) and statistical specificity (high lift) to rank near the top. *and the* fails on lift. A 5-gram that appears only once fails on count. *Met him pike hoses*, *foot and mouth disease*, *snotgreen sea*, *agenbite of inwit* all hit both.

## How phrases are sorted into tabs

- **Incantation** if the phrase has a content token repeated within itself (*tooraloom tooraloom tooraloom*) OR if all occurrences fall in a single paragraph (the Oxen invocation chants).
- **Names & places** if ≥ 1/3 of the non-stopword tokens are proper nouns or scaffold words (*street*, *theatre*, *lord*, *earl*, *honourable*, etc.).
- **Motif** otherwise, requiring at least one "marked" rare content word (global count ≤ 30).

The split is the same idea as separating transposable-element-derived regulatory sequences from non-repetitive ones in genomics: the things you might be tempted to filter out aren't noise, they're a different category of signal that deserves its own treatment.

## Run locally

```bash
pip install -r requirements.txt

# Get the source text
curl -L -o ~/Desktop/ulysses.txt https://www.gutenberg.org/cache/epub/4300/pg4300.txt

# Tokenize paragraphs and detect proper nouns
python3 scripts/embed_ulysses.py            # writes data/paragraphs.json
python3 scripts/compute_rare_pairs.py       # writes data/proper_nouns.txt as a side effect

# Mine recurring phrases
python3 scripts/find_phrases_v5.py          # ~30 sec, writes data/phrases_v5.json

# Render the explorer
python3 scripts/build_phrase_atlas_v8.py    # writes output/phrase_atlas_v8.html

open output/phrase_atlas_v8.html
```

## Methodology

| Detail | Value |
|---|---|
| Source text | Project Gutenberg ebook 4300 |
| Paragraphs | 3,580 (blank-line split, ≥ 80 chars and ≥ 12 words) |
| N-gram lengths | 2 to 5 tokens |
| Minimum repetition | 3 occurrences |
| Apostrophes | normalized U+2019 → ASCII so contractions stay intact |
| Proper-noun detector | mid-sentence capitalization heuristic (capitalized in > 60% of mid-sentence appearances, ≥ 3 such appearances) |
| Variant grouping | phrases sharing the same content-word set are merged into one motif group; canonical is the highest-score member (Motifs / Incantations) or highest-count member (Names) |
| Passage-bound merging | phrases whose occurrences co-locate in the same paragraphs at adjacent positions are merged as fragments of one canonical phrase, provided they share ≥ 2 content tokens |
| Single-paragraph filter | motifs whose entire occurrence list lives in one paragraph are reclassified as incantations |
| Names tab ranking | sorted by occurrence count (so Bloom, Father Conmee, Buck Mulligan surface) rather than by lift-score |
| Snippet window | ~250 characters before first hit + phrase + ~250 chars after last hit, rounded to word boundaries |

## Limitations

- The proper-noun detector is a capitalization heuristic, not real NER. Joyce uses lots of unusual capitalization and lowercase proper nouns (especially in stream-of-consciousness sections); some name strings leak into the Motifs tab, and some genuine motif words like "Horhorn" get flagged as proper.
- The lift score blows up for very rare components, which is why incantation-style phrases with one-off coined words can outrank more book-spanning motifs by raw lift. The `log10(lift) × log(count + 1)` score trades this off against repetition, but the balance is a heuristic.
- Single-paragraph reclassification catches the Oxen invocation chants but a few legitimate phrases that happen to appear in one paragraph (a song lyric repeated within one moment) end up in the Incantations tab.
- The whole pipeline is an n-gram count over plaintext. It can't detect phonetic or semantic motifs that aren't literal repetitions: rhymes, near-paraphrases, and motifs Joyce varies word-by-word slip through.

## What's next

- Cross-text reference: embed *Hamlet*, the *Odyssey*, the KJV Bible in a semantic space and surface candidate source-text allusions for any Ulysses passage. The bookshelf-style annotation Don Gifford did by hand.
- Compare against Gifford's *Ulysses Annotated* to see what the tool finds that's already known versus genuinely novel.
- Run the same pipeline on *Dubliners* and *A Portrait* and diff the motif sets to see what's *Ulysses*-specific versus characteristic of Joyce's prose generally.

## License

MIT. See `LICENSE`.

## Credits

Source text from Project Gutenberg. Lemmatization via NLTK WordNet. Built as a personal tool for re-reading Ulysses with a quantitative companion view.
