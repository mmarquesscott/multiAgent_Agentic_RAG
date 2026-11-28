# Changelog

All significant developments of the Domain-Specific Multi-Agent Agentic Retrieval-Augmented Generation (RAG) framework are documented in this file.

This changelog records the incremental evolution of the framework, from the initial multi-agent architecture to hybrid retrieval, semantic normalisation, domain-specific structured data retrieval, semantic validation and multi-stage evaluation.

## [v0.3.0] — 28 November 2026
This development release captures the implementation of domain-specific structured retrieval, dynamic semantic context selection, SQL semantic validation and multi-stage evaluation.

Full benchmark evaluation, comparative experiments and domain-expert validation remain in progress.

### Added

- Dedicated BPoR and CPMS SQL Agents.
- Integration of structured health and care research databases.
- Domain-specific semantic layers for BPoR and CPMS.
- Semantic representation of database schemas, table grain, column definitions, relationships and domain-specific metrics.
- BPoR-specific clinical terminology and condition-category mappings.
- Dynamic pre-SQL and post-SQL semantic context selection.
- Deterministic SQL validation using SQLGlot.
- Domain-specific business and validation rules.
- Mandatory rule compliance assessment.
- Consolidation of deterministic and LLM-based validation results.
- SQL execution history and intermediate query tracking.
- SQL result completeness and truncation detection.
- SQL execution retry mechanisms.
- Multi-stage evaluation framework covering individual architectural components.
- Evaluation benchmarks for BPoR and CPMS, categorised by question complexity.
- SQL execution accuracy and result comparison metrics.
- Semantic normalisation evaluation metrics.
- SQL-referenced column extraction and semantic context coverage metrics.
- Semantic context token measurement and full semantic layer baseline comparison.
- Structured evaluation reporting and execution logging.
- Unit and integration tests for domain-specific retrieval, semantic context selection and SQL validation.
- Integrated academic research documentation, including the current and earlier versions of the research article, LaTeX source files, bibliography, architectural diagrams and supporting figures.
- Added comprehensive repository documentation describing the research objectives, framework architecture, implementation and evaluation approach.

### Changed

- Enhanced the LangGraph Supervisor to support domain-specific structured and unstructured retrieval workflows.
- Extended semantic normalisation with domain-specific terminology, ambiguity detection and protected entity identification.
- Enhanced SQL Agents with semantic guidance, execution monitoring and retry mechanisms.
- Extended the Reflection Agent to combine deterministic SQL validation with LLM-based semantic assessment.
- Introduced validation-based answer publication, restricting publication to answers that satisfy the required validation criteria.
- Improved the traceability of intermediate agent outputs and supporting evidence.
- Extended evaluation beyond final answer quality to assess individual architectural components.
- Improved repository organisation and exclusion of restricted research datasets, local databases, vector stores and temporary development files.
- Extended repository exclusion rules to protect personal information and exclude original project proposals, temporary LaTeX compilation files and externally distributed document templates.
- Regenerated the current and earlier research article PDFs after removing student identification details from the publication copies.

### Fixed

- Improved handling of unsuccessful and incomplete SQL executions.
- Improved detection of truncated SQL results.
- Corrected semantic context business rule extraction.
- Improved handling of missing reference annotations and missing predictions during evaluation.
- Improved consistency of evaluation metrics and intermediate results.

### In Progress

- Semantic context integration testing.
- Full BPoR and CPMS benchmark evaluation.
- Domain-expert validation of SQL queries and generated answers.
- Comparative evaluation of architectural components.
- Assessment of the contribution of dynamic semantic context selection.
- Final assessment of reflection performance and answer quality.

## [v0.2.0] — 21 October 2026

### Added

- Hybrid retrieval architecture combining dense and sparse document retrieval.
- Dense semantic retrieval using OpenAI embeddings and ChromaDB.
- Sparse lexical retrieval using the BM25 algorithm.
- Weighted fusion of dense and sparse retrieval scores.
- Min-max normalisation of retrieval scores to support comparison and fusion across retrieval mechanisms.
- Configurable retrieval fusion weights and top-k document selection.
- Initial domain-specific semantic normalisation module.
- NIHR and healthcare terminology dictionaries.
- Acronym expansion and canonical concept identification.
- Terminology-based query expansion to improve retrieval relevance.
- Integration of semantic normalisation before routing and retrieval.
- PDF document processing capabilities.
- Supporting tests for retrieval and document processing components.

### Changed

- Extended the initial multi-agent RAG architecture to incorporate hybrid document retrieval.
- Enhanced the LangGraph Supervisor to coordinate the updated retrieval mechanisms.
- Improved query representation through domain-specific semantic normalisation.
- Extended document retrieval beyond embedding-based semantic similarity to incorporate lexical relevance.
- Improved document processing and indexing workflows.
- Improved integration between retrieval, reflection and answer generation components.

### Research Contribution

- Combined semantic and lexical retrieval to address the limitations of individual retrieval approaches.
- Introduced domain-specific terminology normalisation to support the interpretation of specialised UK health and care research terminology.
- Established the architectural foundation for subsequent domain-specific structured data retrieval and semantic validation.

## [v0.1.0] — 17 June 2026

### Added

- Initial multi-agent Agentic RAG architecture.
- LangGraph-based Supervisor for agent orchestration.
- Query routing across exact lookup, SQL and semantic RAG retrieval mechanisms.
- Initial information retrieval and lookup capabilities.
- Embedding-based document retrieval.
- Reflection Agent with FULL, PARTIAL and NONE context grading.
- Conditional query reformulation and retrieval retry mechanisms.
- Dedicated Answer Agent for response generation.
- Final answer reporting, including supporting sources, selected retrieval route and context grade.

### Research Contribution

- Established the foundational multi-agent RAG architecture.
- Introduced agent-based orchestration of heterogeneous information retrieval mechanisms.
- Incorporated reflection and conditional retrieval retry mechanisms to assess and improve the relevance of retrieved evidence.