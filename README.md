# OmniGAIA Workforce

OmniGAIA Workforce is a multimodal multi-agent runner for OmniGAIA-style tasks.
It combines planning, web research, image/OCR, audio, video, document/table
processing, deterministic reasoning, answer normalization, and optional answer
verification into a reproducible benchmark workflow.

This repository contains a project-local runner built on top of CAMEL/OWL
components, plus OmniGAIA-specific skills, tools, MCP server wrappers, and batch
execution utilities.

## Highlights

- Multimodal agent roles for web, image/OCR, audio, video, document/table, and reasoning tasks.
- OmniGAIA batch runner with sharding, aggregation, compact result output, and retry controls.
- Configurable model providers through `config_base/model_api_config.example.json`.
- MCP-based local tools for media, documents, filesystem access, search helpers, and browser/fetch integrations.
- Focused tests for runtime routing, evidence handling, verifier behavior, and non-training optimizations.

## Repository Layout

```text
.
├── camel/                         # Vendored CAMEL/OWL runtime components
├── config_base/                   # Example model, MCP, and OmniGAIA run configs
├── run/                           # Batch shell wrappers
├── script/                        # MCP server helpers and validation scripts
├── skills/                        # Agent role prompts and operating guidelines
├── tests/                         # Regression tests
├── tools/                         # Batch, result, and analysis utilities
├── utils/                         # OmniGAIA runner support code
├── run_omnigaia_workforce.py      # Main OmniGAIA single-run entrypoint
└── tools/run_omnigaia_parallel.py # Batch/sharded execution entrypoint
```

## Setup

Use Python 3.10+ and Node.js 18+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-omnigaia-qwen.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-omnigaia-qwen.txt
```

If you use local Node-based MCP servers, install the helper package set:

```bash
npm install --prefix .mcp-node
```

## Configuration

Copy the example model config and fill in your own provider keys:

```bash
cp config_base/model_api_config.example.json config_base/model_api_config.local.json
```

Do not commit `config_base/model_api_config.local.json`; it is ignored because it contains local API keys.

The default data paths assume you provide OmniGAIA data locally. A common layout is:

```text
data/OmniGAIA/
├── images/
├── audios/
├── videos/
└── test_metadata.json
```

Adjust `config_base/omnigaia120.json` or pass explicit CLI paths if your dataset lives elsewhere.

## Run

Run a small selected set:

```bash
python -u run_omnigaia_workforce.py \
  --idx 0,1 \
  --api_config config_base/model_api_config.local.json \
  --skills_dir skills \
  --mcp_config config_base/mcp_servers.omnigaia.json \
  --output_path results/omnigaia/dev_smoke \
  --enable_answer_verifier \
  --verifier_mode llm
```

Run a 120-sample batch:

```bash
bash run/run_omnigaia120_batch.sh 1 --force
```

Outputs are written under `results/`, which is intentionally ignored.

## Test

```bash
python -m unittest tests.test_non_training_optimizations -v
```

## Open Source Notes

- Local API keys, logs, MCP caches, Playwright session files, benchmark outputs, and internal working notes are ignored.
- CAMEL-derived files retain their original Apache-2.0 notices.
- Rotate any key that was ever stored in a previously committed local config before publishing a public repository.
