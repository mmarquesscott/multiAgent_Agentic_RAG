# Data Governance and Responsible Use of Organisational Information

## 1. Purpose

This project has been developed as part of an MSc in Artificial Intelligence at the University of Leeds. It investigates the application of a domain-specific multi-agent Retrieval-Augmented Generation (RAG) framework to support navigation of the UK health and care research environment.

Organisational information is used to develop, test and evaluate the proposed architecture.

## 2. Data Sources

The framework incorporates structured and unstructured information from multiple sources, including:

- Publicly available NIHR, MHRA, and HRA website content.
- Organisational documentation and research guidance.
- Central Portfolio Management System (CPMS) data (Non-commercial studies only)
- Be Part of Research (BPoR) data.
- Domain-specific terminology and acronym resources.

## 3. Data Ownership and Authorisation

Organisational information remains the property of its respective owners. Its use within this project does not transfer ownership or confer permission for redistribution.

The use of non-public organisational information is subject to the relevant organisational authorisations, information governance requirements and agreed research scope. For this project, I was given authorisation to use CPMS data from non-commercial studies by Fiona Brain, Head of Portfolio Monitoring | RDN Coordinating Centre (RDNCC), and to use BPoR data by Gary Cullen, Senior Product Manager | RDN Coordinating Centre (RDNCC).

I was granted authorisation to use the RDNCC documentation, RDNEA Data Definitions, and CPMS Data Dictionary, to support me creating the semantic normalisation.

## 4. Data Confidentiality and Storage

Restricted organisational datasets and database extracts are maintained within the local research environment and are excluded from the GitHub repository.

Access to these resources is available for the approval board.

## 5. Repository Restrictions

The GitHub repository is intended to contain the software implementation, architecture, documentation and approved supporting resources.

The following resources are excluded from version control:

- Organisational database files and raw data extracts.
- Restricted CSV and JSON datasets.
- Vector stores containing organisational information.
- Confidential organisational documentation.
- API keys, credentials and environment configuration files.
- Local backups containing restricted information.

Git exclusion rules are implemented through the `.gitignore` configuration.

Evaluation results, semantic layers and terminology resources must be reviewed for confidentiality before publication.

## 6. External AI Services

The framework uses large language models and embedding services as part of its retrieval, reasoning and answer-generation processes.

Any transmission of organisational information to external AI services must comply with applicable organisational policies, data protection requirements and approved processing arrangements.

## 7. Data Retention and Disposal

Organisational information and associated backups must be retained and disposed of in accordance with the applicable organisational policies and research authorisations.

## 8. Research Reproducibility

The software implementation and architectural design are intended to support methodological reproducibility.

However, full reproduction of the experimental results may require authorised access to the original organisational datasets.

The availability of the source code does not imply permission to access, reproduce or redistribute restricted organisational information.