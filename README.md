# Health and Care Domain-Specific Multi-Agent RAG Framework with Semantic Normalization

## Project Overview

This repository presents a domain-specific Multi-Agent Retrieval-Augmented Generation (RAG) framework designed to support researchers in navigating the complex health and care research environment in the United Kingdom.

The framework integrates structured and unstructured information retrieval, domain-specific semantic normalisation, multi-agent orchestration, semantic validation and answer generation.

This project forms part of an MSc Artificial Intelligence research project at the University of Leeds.

This repository presents the incremental development of the Health and Care Domain-Specific Multi-Agent RAG Framework with Semantic Normalization. The version history consolidates development snapshots from different stages of the research project. Historical content has been sanitised to exclude confidential information, restricted datasets, third-party teaching materials and local development artefacts. Original development records have been preserved separately.

## Research Objectives

- Investigate the application of multi-agent RAG architectures within the UK health and care research domain.
- Improve the interpretation of domain-specific terminology through semantic normalisation.
- Integrate structured database retrieval with unstructured document retrieval.
- Investigate the contribution of domain-specific semantic layers to SQL generation and validation.
- Assess the contribution of dynamic semantic context selection to retrieval effectiveness and context size reduction.
- Evaluate the contribution of reflection and semantic validation to answer reliability.
- Evaluate individual architectural components alongside overall system performance.

## System Architecture

The framework is implemented using Python, LangChain and LangGraph.

Its main architectural components include:

| Component | Responsibility |
|---|---|
| Semantic Normalisation Module | Acronym expansion, canonical concept identification, ambiguity detection and domain-specific terminology interpretation. |
| Supervisor Agent | Workflow orchestration and query routing. |
| Hybrid Retriever | Dense and sparse retrieval from unstructured information sources. |
| BPoR SQL Agent | Structured retrieval from the BPoR research database. |
| CPMS SQL Agent | Structured retrieval from the CPMS research database. |
| Semantic Context Selector | Dynamic selection of relevant database metadata and domain-specific semantic information. |
| SQL Semantic Validator | Deterministic validation of SQL queries against domain-specific rules. |
| Reflection Agent | Assessment of retrieved evidence and consolidation of deterministic and LLM-based validation results. |
| Answer Agent | Generation of answers based on retrieved and validated evidence. |

## Hybrid Retrieval

The framework combines two complementary document retrieval mechanisms:

- Dense semantic retrieval using OpenAI embeddings and ChromaDB.
- Sparse lexical retrieval using the BM25 algorithm.

Retrieval scores are normalised using min-max normalisation and combined through weighted score fusion.

The retrieval weights and number of selected documents are configurable.

## Domain-Specific Semantic Normalisation

The semantic normalisation module supports the interpretation of specialised UK health and care research terminology through:

- Acronym expansion.
- Canonical concept identification.
- Terminology variants.
- Domain-specific dictionaries.
- Ambiguity detection.
- Protected entity identification.
- Query expansion.

Semantic normalisation is performed before query routing and retrieval.

## Structured Data Retrieval

The framework includes dedicated SQL agents for BPoR and CPMS.

Domain-specific semantic layers provide additional information about:

- Database schemas.
- Table descriptions and grain.
- Column definitions.
- Table relationships.
- Domain-specific metrics.
- Business rules.
- Validation rules.
- Query guidance.

Dynamic semantic context selection operates at two stages:

1. Pre-SQL semantic context selection.
2. Post-SQL semantic context selection.

The selected semantic context supports SQL generation and subsequent validation.

## Reflection and Semantic Validation

The framework combines deterministic SQL validation using SQLGlot with LLM-based semantic assessment.

The Reflection Agent consolidates validation results and assesses the relevance and completeness of retrieved evidence.

The framework also supports SQL execution monitoring, result truncation detection, retry mechanisms and validation-based answer publication.

## Evaluation Framework

The evaluation framework is designed to assess both individual architectural components and overall system performance.

Evaluation areas include:

- Semantic normalisation.
- Query routing.
- Document retrieval.
- Hybrid retrieval effectiveness.
- SQL generation and execution accuracy.
- SQL result correctness.
- Semantic context selection.
- SQL-referenced column coverage.
- Semantic context token measurement.
- Domain-specific rule compliance.
- Reflection performance.
- Final answer quality.

The structured retrieval benchmarks include questions of different complexity levels for BPoR and CPMS.

Full benchmark evaluation, comparative experiments and domain-expert validation remain in progress.

### Deterministic SQL Semantic Validator Evaluation

The deterministic SQL Semantic Validator was evaluated using
12 regression test cases for the BPoR database, covering 60
individual rule assessments.

The regression evaluation achieved:

- Test pass rate: 100% (12/12).
- Rule assessment accuracy: 100% (60/60).
- Mandatory compliance accuracy: 100%.
- SQL parsing accuracy: 100%.

The expected and actual validation status distributions were
identical, comprising 27 PASS, 22 UNKNOWN, 10 FAIL and
1 NOT_APPLICABLE assessments.

These results demonstrate agreement with the expected outcomes
within the defined regression benchmark. They do not establish
generalisation to unseen SQL queries or overall RAG accuracy.

The regression results, including aggregate metrics and
individual test outcomes, are preserved in
`evaluation/sql_semantic_validator/regression_test_results.json`
to support research traceability and reproducibility.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Framework implementation |
| LangChain | LLM integration, retrieval and agent tools |
| LangGraph | Multi-agent workflow orchestration |
| OpenAI | Language models and embeddings |
| ChromaDB | Vector storage and dense retrieval |
| BM25 | Sparse lexical retrieval |
| SQLite | Structured data storage and retrieval |
| SQLGlot | SQL parsing and deterministic validation |
| RAGAS | Retrieval and answer quality evaluation |
| Pytest | Unit and integration testing |

## Installation and Configuration

### Prerequisites

The framework was developed using Python 3.13.1 in a Windows development environment.

The following resources are required to execute the relevant framework components:

- Python 3.13.1.
- Git.
- An OpenAI API key.
- Authorised access to the relevant structured research datasets.
- Locally configured SQLite databases.
- A populated vector store or access to the documents required to construct it.

### Create a Virtual Environment

From the repository root, create a Python virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Python Dependencies

Install the required Python packages:

```powershell
python -m pip install -r requirements.txt
```

Verify dependency consistency:

```powershell
python -m pip check
```

The `requirements.txt` file specifies pinned versions of the principal Python dependencies used in the November 2026 development environment.

### Install Playwright Browser Dependencies

The website crawling components use Playwright. Install its browser binaries before executing the relevant crawling scripts:

```powershell
python -m playwright install
```

### Configure Environment Variables

Configure the OpenAI API key using an environment variable or a local `.env` file, according to the requirements of the relevant framework components.

Example `.env` configuration:

```text
OPENAI_API_KEY=your_api_key_here
```

API keys and other credentials must not be committed to version control.

### Configure Research Data Sources

The framework integrates structured and unstructured health and care research information.

The original research databases, restricted datasets and populated vector stores are not distributed with the current repository snapshot.

Researchers must configure the relevant local data sources and obtain the necessary permissions before executing database-dependent retrieval, document retrieval or evaluation workflows.

### Reproducibility

The framework's Python dependencies are documented using pinned package versions to support reproducibility.

Two dependency configuration files are provided:

- `requirements.txt`: pinned principal dependencies required by the framework and its testing components.
- `requirements-lock.txt`: a snapshot of the installed Python libraries, including transitive dependencies, captured from the November 2026 Windows development environment.

To install the package versions recorded in the development environment snapshot:

```powershell
python -m pip install -r requirements-lock.txt
```

The environment snapshot may include additional packages used during research and experimentation. It is provided to support experimental reproducibility rather than to define the minimum dependencies required to execute the framework. Cross-platform compatibility and installation in a clean environment have not yet been validated.

However, complete experimental reproducibility also depends on:

- Language model and embedding model configurations.
- Availability and versions of the underlying research datasets.
- Database schemas and semantic layer definitions.
- Document collections and vector store configurations.
- Retrieval parameters and fusion weights.
- Evaluation benchmarks and reference annotations.
- Versions of transitive dependencies.

Dependency consistency has been verified in the original development environment. Installation and execution in a separate clean environment remain to be validated.

## Repository Organisation

| Directory | Description |
|---|---|
| `src/agents/` | Multi-agent implementation and orchestration |
| `src/retrieval/` | Retrieval and semantic query normalisation |
| `src/embeddings/` | Embedding generation |
| `src/vectorstore/` | Vector storage integration |
| `src/scraping/` | Website and document processing |
| `src/prompts/` | Agent prompts and instructions |
| `src/evaluation/` | Evaluation components |
| `src/utils/` | Semantic context selection, validation and supporting utilities |
| `scripts/` | Research, database preparation and evaluation scripts |
| `tests/` | Unit and integration tests |
| `data/semantic_layers/` | Domain-specific semantic layer definitions |
| `data/terminology/` | Domain-specific terminology resources |
| `data/Evaluation/` | Structured retrieval evaluation benchmarks |
| `data/ragas_results/` | Selected RAGAS evaluation results |
| `article/` | Academic research documentation |
| `evaluation/` | Deterministic SQL semantic validator regression evaluation results |

## Research Article and Academic Documentation

The `article/` directory contains the current and earlier versions of the research article, LaTeX source files, bibliography, architectural diagrams and supporting figures.

| Location | Description |
|---|---|
| `article/report.pdf` | Current research article |
| `article/report.tex` | Current LaTeX source |
| `article/Version 0.1/` | Earlier version of the research article |
| `article/figures/` | Architectural diagrams and supporting figures |
| `article/lit.bib` | Shared bibliography |

### Compiling the Research Article

The article uses the Springer proceedings document class (`svproc.cls`) and requires a LaTeX distribution with Biber.

The Springer document class is not distributed with this repository and must be obtained separately from the appropriate publisher's template.

The earlier article PDF has been regenerated using the shared bibliography and figures available in the current repository. It is therefore a reconstructed publication copy rather than an unchanged historical PDF.

Original project proposals containing personal information and temporary LaTeX compilation files are excluded from version control.

## Data Availability and Confidentiality

The repository includes selected research resources, semantic layer definitions, terminology resources, evaluation benchmarks and evaluation results.

Restricted research datasets, local databases, vector stores, credentials and confidential development resources are excluded from the current repository snapshot.

Access to the original structured research databases is subject to the applicable organisational permissions and data governance requirements.

Consequently, reproducing the complete evaluation may require authorised access to additional datasets and local configuration.

## Project Evolution

| Version | Development period | Main contribution |
|---|---|---|
| v0.1.0 | June 2026 | Initial multi-agent Agentic RAG architecture |
| v0.2.0 | October 2026 | Hybrid retrieval and semantic normalisation |
| v0.3.0 (planned) | November 2026 | Domain-specific structured retrieval, semantic layers, reflection, SQL validation and multi-stage evaluation |

See [CHANGELOG.md](CHANGELOG.md) for a detailed description of the framework's development.

## Project Status

This framework is under active research and development.

Full benchmark evaluation, domain-expert validation, comparative experiments and final assessment of architectural contributions are ongoing.

## Author

Marlene Scott

MSc Artificial Intelligence

University of Leeds, United Kingdom
