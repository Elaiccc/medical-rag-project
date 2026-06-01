# Medical RAG Project

This repository contains a week-by-week medical retrieval-augmented generation (RAG) prototype built on PMC/PubMed Central article data. The pipeline parses and cleans article metadata, chunks medical abstracts, builds vector and BM25 indexes, retrieves and reranks evidence, assembles context, generates answers with a local Ollama LLM, and evaluates generated answers against reference responses.

The repository is prepared for GitHub with source code, documentation, and small reference answers only. Large raw data, local indexes, generated outputs, and caches are intentionally excluded.

## Repository Structure

```text
scripts/
  w0/  Environment and smoke-test utilities
  w1/  PMC XML parsing, canonical article extraction, cleaning, and analysis
  w2/  Chunk dataset creation and validation
  w3/  Chroma vector index construction and vector retrieval tests
  w4/  Rule-based medical query understanding
  w5/  BM25 retrieval, hybrid retrieval, fusion, and reranking
  w6/  Context assembly and prompt templates
  w7/  Local LLM generation pipeline
  w8/  Cached generation, batch testing, and answer evaluation
BGBGBG/
  Weekly PDF reports
data/pmc/reference_answers/
  Small reference answers used by evaluation scripts
```

## Pipeline Stages

1. Parse PMC XML and build a canonical article table.
2. Flag and clean invalid or container-like records.
3. Analyze text lengths and decide chunking strategy.
4. Build and validate retrieval chunks.
5. Build a Chroma vector index and a BM25 lexical index.
6. Run query understanding, vector search, BM25 search, fusion, and reranking.
7. Assemble a compact evidence context.
8. Generate a medical answer with a local Ollama model.
9. Cache deterministic generation stages and evaluate final answers.

## Setup

Use Python 3.10+ from the project root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Generation scripts expect a local Ollama server. The default model in the scripts is `qwen3:8b`, but you can pass another local model with `--model-name`.

```bash
ollama serve
ollama pull qwen3:8b
```

## Main Entry Points

### Build Canonical Articles

Requires local PMC XML folders and a local PMC manifest under `data/pmc/`. These files are not tracked in Git.

```bash
python3 scripts/w1/build_canonical_articles.py \
  --manifest "data/pmc/oa_comm_xml.PMC0-5.csv" \
  --pmc-root "data/pmc" \
  --outdir "data/pmc/output_canonical_articles"
```

```bash
python3 scripts/w1/flag_and_clean_canonical_articles.py \
  --input "data/pmc/output_canonical_articles/canonical_articles.csv" \
  --outdir "data/pmc/output_canonical_articles_cleaned"
```

### Build and Validate Chunks

```bash
python3 scripts/w2/build_chunk_dataset.py \
  --cleaned "data/pmc/output_canonical_articles_cleaned/cleaned_articles.csv" \
  --chunk-flags "data/pmc/output_block4_final/block4_chunking_flags.csv" \
  --outdir "data/pmc/output_chunk_dataset_v3" \
  --tokenizer "BAAI/bge-base-en-v1.5" \
  --max-tokens 512 \
  --chunk-overlap 80
```

```bash
python3 scripts/w2/validate_chunk_dataset.py \
  --chunks "data/pmc/output_chunk_dataset_v3/chunks.parquet" \
  --outdir "data/pmc/output_chunk_validation_v3" \
  --max-tokens 512
```

### Build Retrieval Indexes

```bash
python3 scripts/w3/build_vector_index.py \
  --chunks "data/pmc/output_chunk_dataset_v3/chunks.parquet" \
  --persist-dir "data/pmc/chroma_index_bge_base" \
  --collection-name "pmc_chunks_bge_base" \
  --model-name "BAAI/bge-base-en-v1.5" \
  --batch-size 64
```

```bash
python3 scripts/w5/bm25_retriever.py build \
  --chunks "data/pmc/output_chunk_dataset_v3/chunks.parquet" \
  --outdir "data/pmc/bm25_index"
```

### Run Retrieval

```bash
python3 scripts/w5/retrieval_pipeline.py \
  --query "What is the effect of metformin on cardiovascular disease after 2020?" \
  --chroma-dir "data/pmc/chroma_index_bge_base" \
  --collection-name "pmc_chunks_bge_base" \
  --bm25-dir "data/pmc/bm25_index" \
  --embedding-model "BAAI/bge-base-en-v1.5" \
  --reranker-model "BAAI/bge-reranker-base" \
  --fusion-strategy "rrf" \
  --top-k-vector 5 \
  --top-k-keyword 5 \
  --top-k-final 8 \
  --outdir "data/pmc/output_retrieval_pipeline"
```

### Run Cached Generation

```bash
python3 scripts/w8/medical_generation_pipeline_cached.py \
  --query "What is the effect of metformin on cardiovascular disease after 2020?" \
  --retrieval-json "data/pmc/output_retrieval_pipeline/retrieval_pipeline_output.json" \
  --model-name "qwen3:8b" \
  --base-url "http://localhost:11434" \
  --output-dir "data/pmc/output_medical_generation_cached"
```

### Run Batch Generation and Evaluation

```bash
python3 scripts/w8/test_generation_with_eval.py \
  --retrieval-json "data/pmc/output_retrieval_pipeline/retrieval_pipeline_output.json" \
  --model-name "qwen3:8b" \
  --base-url "http://localhost:11434" \
  --reference-dir "data/pmc/reference_answers" \
  --output-dir "data/pmc/output_generation_eval_tests"
```

## Helper and Test Scripts

- `scripts/w4/query_understanding.py`: standalone query cleaning, synonym expansion, and time-filter extraction.
- `scripts/w5/multipath_retriever.py`: lower-level vector plus BM25 retrieval with fusion.
- `scripts/w5/reranker.py`: standalone reranking experiment.
- `scripts/w6/context_assembler.py`: converts retrieval JSON into a token-budgeted evidence context.
- `scripts/w6/prompt_templates.py`: previews prompt stages.
- `scripts/w7/llm_generator.py`: direct Ollama generation helper.
- `scripts/w3/test_vector_retrieval.py`: vector retrieval quality checks.
- `scripts/w7/test_generation_pipeline.py`: batch generation test without evaluation.
- `scripts/w0/check_pmc_xml.py` and `scripts/w0/test_chroma.py`: early smoke-test utilities.

## Excluded Local Data

The following folders/files are intentionally ignored because they are large, local, reproducible, or generated:

- `data/pmc/PMC000xxxxxx/` through `data/pmc/PMC005xxxxxx/`: raw PMC XML article data.
- `data/pmc/oa_comm_xml.PMC0-5.csv`: local PMC manifest, about 153 MB in this workspace.
- `data/pmc/output_canonical_articles*/`: derived canonical/cleaned article tables, several GB.
- `data/pmc/output_chunk_dataset_v3/`: generated chunk datasets, several GB.
- `data/pmc/chroma_index_bge_base/` and `chroma_db/`: local Chroma vector databases.
- `data/pmc/bm25_index/`: local BM25 pickle index artifacts.
- `data/pmc/output_*`: generated analysis, retrieval, generation, and evaluation outputs.
- `data/pmc/generation_cache/`: local LLM generation cache.
- `__pycache__/`, `.DS_Store`, virtual environments, and other local runtime artifacts.

Only `data/pmc/reference_answers/*.txt` is kept from `data/` because those files are small and support evaluation examples.
