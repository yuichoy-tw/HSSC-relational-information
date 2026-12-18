# Relational information for stock forecasting

Supporting implementation materials for the manuscript:

**Does relational information offer incremental predictive value? Evidence from corporate governance and LLM-derived business relations**

Patrick Puiyui Choy and Szu-Hao Huang  
Department of Information Management and Finance, National Yang Ming Chiao Tung University, Taiwan

Submitted to *Humanities and Social Sciences Communications*.

## Research overview

The study examines whether relatively persistent corporate relational information complements dynamic market information in stock forecasting. It uses 475 Taiwan-listed firms over 2013–2022, with industry-level analysis across five industries and rolling out-of-sample testing in 2017–2022.

| Setting | Information used | Forecasting framework |
| --- | --- | --- |
| A | Sequential market information | Market-only LSTM |
| B | Market information and explicit corporate governance relations | Relational Stock Ranking (RSR) |
| C | Setting B inputs plus learned representations of a governance-and-business knowledge graph | KG-augmented RSR |

Company business descriptions are structured into semantic relations using a large language model (LLM). These relations are combined with structured governance relations in a knowledge graph (KG), which is encoded using TransE or Relational Graph Convolutional Networks (RGCN). The learned company representations are added to the existing RSR representations through feature concatenation. The primary purpose of KG representation learning is downstream financial forecasting, rather than missing-link prediction.

The B-to-C comparison examines the incremental predictive value of the business-enriched KG representation conditional on the existing market and governance inputs. That representation contains both governance and business information; the comparison does not separately identify the effect of business relations alone.

## Repository contents

| File | Description |
| --- | --- |
| [`LLMAKG_script.py`](LLMAKG_script.py) | LLM-based keyword extraction and semantic relation generation using Ollama. |
| [`pykEmb_TempRelRankKG.ipynb`](pykEmb_TempRelRankKG.ipynb) | PyKEEN training, held-out triple evaluation and entity embedding export for TransE or RGCN. |
| [`MODEL_IMPLEMENTATION.md`](MODEL_IMPLEMENTATION.md) | Detailed workflow, model extension, implementation provenance and reproducibility qualifications. |
| [`data/README.md`](data/README.md) | TEJ access restrictions, research input schemas and preprocessing requirements. |

## Implementation workflow

```mermaid
flowchart TD
    A[Company business descriptions] --> B[LLM keyword and relation extraction]
    B --> C[Combined knowledge graph]
    G[Structured governance relations] --> C
    C --> D[Nominal 90:10 triple split]
    D --> E[TransE or RGCN using PyKEEN]
    E --> F[Entity mapping and embeddings]
    F --> H[Company selection and ticker alignment]
    H --> I[Fixed company KG representations]
    M[Sequential market data] --> J[LSTM representations]
    J --> K[RSR relational propagation]
    G --> K
    J --> L[Feature concatenation]
    K --> L
    I --> L
    L --> N[Return prediction and stock ranking]
```

Graph construction and company selection/ticker alignment are prerequisites documented in the supporting files; their complete preprocessing implementations are not included. The nominal random triple split is distinct from the chronological financial forecasting split.

## Using the supplied implementation

### 1. LLM-based business relation extraction

The script requires Python, pandas, requests, tqdm and a running Ollama service. The default model is `llama3.1`.

```bash
python -m pip install pandas requests tqdm
ollama pull llama3.1
```

Supply a CSV with the exact column names specified in [the data documentation](data/README.md). From the repository root, run:

```bash
python LLMAKG_script.py --input_csv companies.csv --output_keywords keywords.json --output_relations relations.json
```

Use `python LLMAKG_script.py --help` for configurable parameters. The script produces JSON keywords and relation records. Only use inputs that you are authorised to process.

### 2. Knowledge graph embeddings

Use a compatible Python environment with Jupyter, PyKEEN, PyTorch and pandas. The historical notebook kernel recorded Python 3.8.8; exact historical library versions are not established. A working CUDA environment is required for the preserved default device (`cuda:0`), or the device must be changed explicitly.

Prepare the headerless, tab-separated head–relation–tail training and testing files described in [the data documentation](data/README.md). For the notebook's default example, place them relative to its working directory as follows:

```text
202106/
    train2id_HRCRFL_pyk.txt
    test2id_HRCRFL_pyk.txt
```

Open `pykEmb_TempRelRankKG.ipynb`, configure the snapshot year, representation model and dimension, and execute the cells in order. The default example uses RGCN, 10 dimensions and 100 epochs. These example settings do not describe every reported experiment. The notebook saves the trained model, evaluation output, entity-to-ID mapping and entity representation matrix.

The testing factory uses the training mappings, so the effective held-out proportion may be smaller than 10%. The available historical 90:10 implementation is the reference adopted for this repository; correspondence to every historical run has not been independently verified.

### 3. Integration into the forecasting framework

The exported entity matrix must first be converted into an industry-specific company matrix ordered identically to the forecasting tickers. See [data preparation](data/README.md) for the expected NumPy file convention and [model implementation](MODEL_IMPLEMENTATION.md) for the feature-integration procedure.

The KG-specific operations consist of loading the aligned company embeddings, treating them as fixed tensors, and concatenating them with the temporal and governance-propagated representations. The underlying forecasting implementation uses the TensorFlow 1.x graph API and builds on the [RSR implementation by Feng et al.](https://github.com/fulifeng/Temporal_Relational_Stock_Ranking). The integration procedure is documented rather than supplied as executable forecasting code. The KG embeddings remain fixed during downstream training and do not directly enter the TGC weighting calculation.

## Data availability

The underlying data are obtained from Taiwan Economic Journal (TEJ) databases. Access is subject to licensing restrictions, and researchers should obtain appropriate permission or a licence directly from TEJ:

**Official TEJ website:** <https://www.tejwin.com/en/>

No proprietary TEJ datasets are distributed here. Access to the code does not confer rights to the source data or derived artifacts. See [`data/README.md`](data/README.md) for input definitions, formats and transformations.

## Scope and reproducibility

This repository provides selected implementation materials, not a complete end-to-end reproduction package. It does not include licensed data, the complete preprocessing and ticker-alignment implementation, the full modified RSR forecasting program or all experimental execution scripts.

The available preprocessing implementation uses annual governance snapshots and a common LLM-derived business-relation file. Historical availability of the underlying company descriptions at each applicable cutoff must be established separately. Exact numerical reproduction is not guaranteed because historical software versions and all run configurations have not been independently established, and the LLM extraction and KG training procedures do not specify all random or sampling parameters. See [`MODEL_IMPLEMENTATION.md`](MODEL_IMPLEMENTATION.md) for further details.

## Attribution and licensing

The forecasting framework builds on Feng et al. (2019), and KG representation learning uses PyKEEN (Ali et al., 2021). Their library and full forecasting implementations are not reproduced here.

- [Temporal Relational Stock Ranking](https://github.com/fulifeng/Temporal_Relational_Stock_Ranking): upstream repository identifying GNU Affero General Public License v3.0 (AGPL-3.0).
- [PyKEEN](https://github.com/pykeen/pykeen): knowledge graph representation-learning library.

The complete adapted RSR implementation is not redistributed in this repository. No additional software licence is granted for the authors' materials in this repository. Applicable third-party licence terms and copyright notices remain in effect. TEJ data access and redistribution are governed separately by the applicable data licence.

## References

- Feng F, He X, Wang X, Luo C, Liu Y, Chua T-S (2019). Temporal relational ranking for stock prediction. *ACM Transactions on Information Systems* 37(2), 1–30.
- Ali M, Berrendorf M, Hoyt CT, Vermue L, Sharifzadeh S, Tresp V, Lehmann J (2021). PyKEEN 1.0: A Python library for training and evaluating knowledge graph embeddings. *Journal of Machine Learning Research* 22(82), 1–6.

## Citation

If referring to this study, please cite the manuscript by Patrick Puiyui Choy and Szu-Hao Huang using the title above. Publication details and a DOI may be added when available.
