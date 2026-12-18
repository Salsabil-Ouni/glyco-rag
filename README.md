# Glyco RAG: questions on glycomics and glycoproteomics

A small Retrieval-Augmented Generation (RAG) project. It answers questions in French or English
using only four open-access glycobiology documents. Each answer cites its source as `[document, p. X]`
and the app refuses when the documents do not contain the answer.

## Corpus (`data/`)

| File | Document | Pages | License |
|---|---|---|---|
| `mirage_guidelines_update_2025.pdf` | Lisacek et al. *Update and New Implementation of the MIRAGE Reporting Guidelines for Mass Spectrometry Experiments in Glycoscience*. Mol Cell Proteomics 2025. [PMC12891849](https://pmc.ncbi.nlm.nih.gov/articles/PMC12891849/) | 8 | CC BY 4.0 |
| `glycopost_2021.pdf` | Watanabe et al. *GlycoPOST realizes FAIR principles for glycomics mass spectrometry data*. Nucleic Acids Res 2021. [PMC7778884](https://pmc.ncbi.nlm.nih.gov/articles/PMC7778884/) | 6 | CC BY 4.0 |
| `carbarrayart_2022.pdf` | Akune et al. *CarbArrayART: a new software tool for carbohydrate microarray data storage, processing, presentation, and reporting*. Glycobiology 2022. [PMC9191619](https://pmc.ncbi.nlm.nih.gov/articles/PMC9191619/) | 4 | CC BY 4.0 |
| `glycopost_unicarbdr_2025.pdf` | Takahashi et al. *Cooperation of GlycoPOST and UniCarb-DR towards a comprehensive glycomics data repository workflow*. Anal Bioanal Chem 2025. [PMC11782440](https://pmc.ncbi.nlm.nih.gov/articles/PMC11782440/) | 9 | CC BY 4.0 |
| **Total** | 4 documents, all with selectable text | **27** | |

The license of each PDF was checked twice: in the PMC Open Access metadata and in the license statement printed in the PDF.
The PDFs were downloaded from the PMC Open Access dataset (`pmc-oa-opendata` bucket). `data/sources.csv` lists file, title, URL and license.

## Install and run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then put your own key in .env:  GROQ_API_KEY=...

python ingest.py              # steps 1-5: load, parse + clean, chunk, embed, index into chroma_db/
python tests/run_tests.py     # the 5 tests (add --extra for 2 former failure cases, --no-rerank to compare)
streamlit run app.py          # web interface
```

The first run downloads the embedding model from Hugging Face (about 470 MB).

## Pipeline: the 8 steps of the specification, with file and function

| # | Step | File | Function(s) |
|---|---|---|---|
| 1 | Loading | `src/loader.py` | `list_pdfs()` |
| 2 | Parsing & Preprocessing | `src/loader.py` + `src/preprocess.py` | `load_pdf()`, `load_documents()` (PyMuPDF, one record per page: `source`, `page`, `text`) + `clean_pages()` (uses `normalize_unicode()`, `find_repeated_lines()`, `dehyphenate()`, `drop_references()`, `clean_text()`) |
| 3 | Chunking & Metadata (`source`, `page`, `chunk_index`, id) | `src/chunking.py` | `chunk_pages()` (`get_splitter()`) |
| 4 | Embeddings (384 dimensions, normalized) | `src/embeddings.py` | `embed_texts()`, `embed_query()` |
| 5 | Indexing & Storage (Chroma, HNSW, cosine, persistent) | `src/vectorstore.py` | `index_chunks()`, `get_collection()` |
| 6 | Retrieval (Top-k = 4, with source, page, distance) | `src/retrieval.py` | `retrieve()` → `dense_search()`; optional extension: `rerank()` in `src/reranker.py` |
| 7 | Context Augmentation (prompt) | `src/prompt.py` (+ `src/retrieval.py`) | `SYSTEM_PROMPT`, `USER_PROMPT_TEMPLATE`, `format_context()`, `build_messages()`; optional extension: `expand_with_neighbors()` |
| 8 | Answer Generation (Groq) + sources + refusal | `src/generation.py` | `answer_question()` (`call_llm()`, `check_citations()`) |
| - | All settings | `src/config.py` | constants |
| - | Ingestion script (steps 1 to 5, prints intermediate results) | `ingest.py` | `main()` |
| - | Web app (question, answer, sources, diagnostic mode, history) | `app.py` | Streamlit |
| - | Tests T1 to T5 | `tests/run_tests.py` | `main()` |

Re-ranking and context expansion are optional extensions: they are added on top of the required steps and replace none of them (`USE_RERANKER = False` and `NEIGHBOR_WINDOW = 0` give the plain pipeline).

## Technical choices

| Topic | Choice | Why |
|---|---|---|
| PDF parsing | PyMuPDF `page.get_text("text")`, default reading order | Fast and keeps page numbers. `sort=True` was avoided because it mixes the two columns of journal layouts. |
| Cleaning | NFKC normalization, removal of zero-width characters, rejoining of hyphenated line breaks, running header/footer removal (lines repeated on ≥50% of pages, digits masked), reference lists removed | See "Text quality" below. 132,594 → 102,857 characters. |
| Chunking | `RecursiveCharacterTextSplitter`, 800 characters, 120 overlap, separators `\n\n`, `\n`, `. `, ` `, with `keep_separator="end"` | Chunks stay within one page, so every chunk has exactly one page number to cite. **164 chunks** (mean 649 characters). |
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions, `normalize_embeddings=True`, `max_seq_length` raised from 128 to **256** tokens | The model is multilingual, so French questions work on English documents. An 800-character chunk is about 160 tokens (max about 310), so the default 128 would have cut the end of 134 of the 165 chunks. |
| Vector store | Chroma `PersistentClient("chroma_db/")`, collection `glycobiology`, `hnsw:space = cosine`, `embedding_function=None` | Vectors always come from our own model. Distance = 1 − cosine similarity. **164 vectors, dimension 384.** |
| Retrieval | Two stages: dense search fetches **30 candidates**, a multilingual cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) re-scores each (question, chunk) pair, and the best **k = 4** are kept | The bi-encoder alone missed precise facts (see X1/X2 below). A cross-encoder reads question and chunk together, so it is much more precise, but too slow to run on the whole corpus. 20 candidates were not enough (one gold chunk was at dense rank 28). `BAAI/bge-reranker-v2-m3` ranked slightly better but took about 16 s per question on CPU, against about 1.5 s; it is one line away in `src/config.py`. `USE_RERANKER = False` turns this stage off. |
| Context expansion | `NEIGHBOR_WINDOW = 1`: each of the 4 retrieved chunks brings the chunk just before and just after it (same document) into the prompt, each with its own page label, ordered as in the document (about 10 to 12 passages, about 6,000 characters) | With 800-character chunks, a list can be cut at a chunk boundary, and the 120-character overlap only carries over whole sentences that fit (see X2). Retrieval, the threshold and the Top-k diagnostic view are unchanged. `0` turns it off. |
| Citation check | Every `[document, p. X]` in the answer is compared with the pages actually sent to the LLM; unknown pages are reported as invalid (warning in the app and tests). The "Sources" line lists the valid citations used in the answer | During development the model cited "p. 10" for a 4-page paper, because the context headers were numbered "Passage 10". The headers are now `### SOURCE: [document, p. X]` with no numbers. |
| Refusal threshold | `DISTANCE_THRESHOLD = 0.50` on the best dense distance among the 4 final chunks | Measured: answerable questions have a best distance of 0.24–0.35, the out-of-corpus T5 0.58, and off-topic questions 0.62–0.88. 0.50 sits in the gap. Above it, the LLM is not called. |
| LLM | Groq, `openai/gpt-oss-20b`, temperature 0, `reasoning_effort="low"` | Small, fast open-weight model served free by Groq; temperature 0 for reproducible answers. `llama-3.1-8b-instant` was the first choice, but Groq has retired it (the API answers 404 `model_not_found`, Dec 2026). Change `GROQ_MODEL` in `src/config.py` to use another model. |
| Prompt | Answer only from the context, cite `[document, p. X]`, answer in the question's language, use a fixed refusal sentence, give partial answers when only part is covered | Two refusal layers: the distance threshold before the LLM, and the prompt rule inside it. |
| Secrets | `GROQ_API_KEY` is read from `.env` with python-dotenv; `.env` is git-ignored | No key is stored in any tracked file. |

## Text quality findings (after extraction)

- **Hyphenated line breaks** such as `Gly-\ncomics`, `Glyco-\nPOST` and `UniCarb-\nDR`. The fix uses rules: lowercase-lowercase pairs are joined; the hyphen is dropped if the joined word appears elsewhere in the text; otherwise it is kept. A known side effect: real compounds broken at the line end lose their hyphen (`sequencedefined`, `microarraybased`).
- **Broken glycan notation** in CarbArrayART: the PDF uses the German `ß` instead of `β` (`Galß`), and a line break cuts linkages (`NeuAcα-\n3Galß`). These are repaired to `NeuAcα-3Galβ-4Glcβ-Cer32`.
- **Ligatures and odd characters**: `ﬁ`, en-spaces (U+2002), non-breaking hyphens (U+2011), and zero-width spaces inside Springer URLs (`glyco​post`). Accents written as a separate glyph (`Vizca´ıno`) are rebuilt as `Vizcaíno`.
- **Running headers and footers** (`D1524 Nucleic Acids Research...`, `Mol Cell Proteomics (2026) 25(2) 101473`, `Y. Takahashi et al.`) are removed. One truncated running title in the Springer paper remains.
- **Tables**: PyMuPDF found no real tables. The MIRAGE "Table 1" is a short list that extracts as linear text, and the full MIRAGE checklist is only in the supplementary data, which is not in the corpus.
- **Layout**: the MIRAGE first page has a narrow sidebar ("In Brief"), which gives short lines that are merged by cleaning. Figure captions are mixed into the body text.
- **Reference lists** were removed because they are dense with names and titles and pollute retrieval.

## Test results (`python tests/run_tests.py`, re-ranker on)

| Test | Question | Result | Best distance |
|---|---|---|---|
| T1 explicit | Which proteomics repository system was GlycoPOST adapted from? | "jPOST repository system" [glycopost_2021, p. 2] ✅ | 0.312 |
| T2 explicit (FR) | Comment s'appelle l'outil qui permet de visualiser les résultats d'identification dans GlycoPOST pendant la période d'embargo ? | "MiniCarb-Viewer" [glycopost_unicarbdr_2025, p. 7 and p. 3] ✅ | 0.390 |
| T3 several passages | What roles do GlycoPOST, UniCarb-DR and GlyTouCan each play in the GlyCosmos portal? | Raw data + identification results / GlycoWorkbench identification results with web visualisation / glycan accession numbers, each cited to its own page in 3 documents ✅ | 0.295 |
| T4 reworded | In which file types can the glycan array software developed at Imperial College save its processed results for reporting? | "Excel, PDF, and Word" [carbarrayart_2022, p. 3] ✅ | 0.354 |
| T5 absent | At what temperature and for how long should PNGase F digestion be incubated to release N-glycans? | Refused by the threshold (0.578 > 0.50), LLM not called; re-rank scores all below -7 ✅ | 0.578 |

T5 was checked against the full text: PNGase F is named once (glycopost_unicarbdr_2025, p. 1), and no document gives an incubation temperature or time.

### Former failures, fixed by re-ranking and context expansion (`--extra`)

`python tests/run_tests.py --extra` runs two more cases; add `--no-rerank` to compare with dense retrieval only.

| Case | Question | Dense only | + re-ranker | + re-ranker + neighbouring chunks (final) |
|---|---|---|---|---|
| X1 | What are the five metadata presets that GlycoPOST uses...? | Gold chunk at rank 28, LLM refuses ❌ | Gold chunk at rank 1, all 5 presets ✅ | All 5 presets [glycopost_2021, p. 2] ✅ |
| X2 | The four MIRAGE sections + the Quantification & Statistics subsections | Subsections chunk at rank 6; only the 4 sections ⚠️ | Rank 2, but "Assessments" is in the next chunk, so the answer says "two subsections" ⚠️ | 4 sections + all 3 subsections (Quantification Method Description, Quantification Processing, Assessments) ✅ |

### Remaining limitations

- In X2 the model cites everything to p. 5, although the four sections come from p. 4: citations are at the right document but not always at the exact page when an answer combines neighbouring pages.
- The small bi-encoder still needs the re-ranker: without it, precise facts can rank far down (rank 28 for X1).
- Answers take about 3 to 5 s on CPU (re-ranking about 1.5 s plus the Groq call).
