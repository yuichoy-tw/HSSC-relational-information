# Model implementation

Supporting documentation for *Does relational information offer incremental predictive value? Evidence from corporate governance and LLM-derived business relations*, by Patrick Puiyui Choy and Szu-Hao Huang.

## 1. Purpose and information settings

The study examines the incremental predictive value of relational information for stock forecasting. It uses three nested information settings:

| Setting | Information | Forecasting framework |
| --- | --- | --- |
| A | Historical market information | Market-only LSTM |
| B | Market information and explicit corporate governance relations | Relational Stock Ranking (RSR) |
| C | Setting B inputs plus learned representations of a governance-and-business knowledge graph (KG) | KG-augmented RSR |

Setting C retains the core RSR relational propagation mechanism and forecasting objective, while expanding the input to the prediction layer. The additional representation encodes both governance and LLM-derived business relations; it is not a business-only embedding. The study uses TransE and RGCN as alternative representation-learning methods, rather than proposing a new KG embedding algorithm.

## 2. Implementation workflow

### 2.1 Business relation extraction

[`LLMAKG_script.py`](LLMAKG_script.py) uses an LLM through Ollama to extract core business keywords from company descriptions and generate semantic relations between companies and those keywords. The supplied script defaults to `llama3.1`, three keywords per company and three candidate relations per company–keyword pair. The relation prompt asks the LLM to return its most reasonable candidate; the Python code does not independently rank the candidates.

The resulting JSON relations are converted into head–relation–tail triples using stock identifiers as company heads. These are combined with structured TEJ-derived relations, including shareholding, governance roles, control, group representation and fund ownership.

### 2.2 Knowledge graph preparation and embedding generation

The available preprocessing implementation constructs June-specific governance snapshots, appends the business-relation triples, and exports the combined graph as headerless, tab-separated triples. It randomly shuffles the triples and partitions them into nominal 90% training and 10% testing subsets.

[`pykEmb_TempRelRankKG.ipynb`](pykEmb_TempRelRankKG.ipynb) is a cleaned copy of the available historical embedding implementation. It accepts the following files for a selected snapshot (June 2021 shown as an example):

```text
202106/
    train2id_HRCRFL_pyk.txt
    test2id_HRCRFL_pyk.txt
```

The notebook trains TransE or RGCN using PyKEEN. Its default example uses RGCN with an embedding dimension of 10 and 100 epochs; these defaults are not a specification of every experimental configuration in the manuscript. The testing factory reuses the training entity and relation mappings, so triples with unseen entities or relations may be excluded from evaluation. The effective mapped testing proportion may therefore differ from 10%.

Held-out triple evaluation is retained as part of the embedding implementation. The primary research objective is to learn entity representations for downstream financial forecasting, not to establish link-prediction performance. This triple split is distinct from the chronological training, validation and testing windows of the financial forecasting experiments.

After training, the notebook exports the entity-to-ID mapping and entity representation matrix. It does not directly produce the industry-specific company matrices required by the forecasting model.

### 2.3 Company embedding selection and alignment

For each forecasting universe, the corresponding listed-company embeddings must be selected using the entity-to-ID mapping and arranged in exactly the same ticker order as the market and governance inputs. Identifiers should be preserved as strings; missing companies must be identified explicitly. Equal matrix dimensions alone do not establish correct alignment.

The forecasting implementation expects a NumPy array of shape `(N, D)`, where `N` is the number of stocks in the forecasting universe and `D` is the KG embedding dimension. The historical filename convention is:

```text
../data/20YY06/kg_emb_HRCRFL_<MODEL>_<D>D_ind<INDUSTRY>.npy
```

The path is relative to the forecasting working directory. Company selection, ticker alignment and the industry-specific NumPy export are preprocessing prerequisites, not operations implemented by the released embedding notebook. The historical alignment procedure is not independently reproduced by this package.

## 3. Extension to the RSR forecasting model

The underlying RSR framework follows Feng et al. (2019). Its LSTM processes sequential market features, and its temporal graph convolution component aggregates market representations using explicit governance relations. Our extension adds the independently learned KG representations at the feature-fusion stage, after relational propagation.

For a given forecasting universe, let `H` be the LSTM representation dimension and `D` the KG embedding dimension. The three representations are:

| Tensor | Description | Shape |
| --- | --- | --- |
| `seq_emb` | Final LSTM sequence representation | `(N, H)` |
| `outputs_proped` | Governance-based propagated market representation | `(N, H)` |
| `relation_kg` | Fixed pretrained company KG representation | `(N, D)` |
| `outputs_concated` | Concatenated representation | `(N, 2H + D)` |

The KG-specific extension consists of three operations:

1. Load the aligned company embedding matrix of shape `(N, D)` using the filename convention in Section 2.3.
2. Treat the matrix as a fixed tensor of 32-bit floating-point values during forecasting training.
3. Concatenate the temporal, governance-propagated and KG representations along the feature dimension, after the RSR relational propagation step.

For company $i$, let $h_i$ be its temporal representation, $r_i$ its governance-propagated representation, and $k_i$ its fixed KG representation. The combined feature vector is:

$$
z_i = [h_i \Vert r_i \Vert k_i], \qquad z_i \in \mathbb{R}^{2H+D}.
$$

Here, $\Vert$ denotes concatenation. Stacking these vectors in forecasting ticker order yields a matrix of shape `(N, 2H + D)`.

In the reported configuration, `outputs_concated` is passed directly to the existing RSR prediction layer. Its input dimension increases from `2H` to `2H + D`. The forecasting objective retains the regression and pairwise ranking loss terms; the KG embeddings themselves remain fixed during downstream training.

The KG representation does not directly enter the temporal graph convolution weighting calculation. The original relational component is still used; the extension enriches the features available to the prediction network. The downstream trainable parameters, including those of the relational component, can nevertheless respond to the additional features during joint forecasting optimisation.

This description documents the integration procedure rather than providing executable forecasting code. The LSTM, relational propagation, prediction layer, ranking objective and experimental training loops are not redistributed here.

## 4. Temporal alignment and reproducibility

The manuscript describes rolling chronological forecasting windows and relational snapshots fixed at the June cutoff of the final training year. The available preprocessing script uses year-specific governance records but reuses a common LLM-derived business-relation file across snapshots. The historical availability of the underlying company descriptions must therefore be established separately; the code alone does not establish that all business information was available at each cutoff.

The nominal 90:10 implementation is the available historical reference adopted for this release. The precise correspondence between that archived implementation and every historical run has not been independently verified. The original split and embedding pipeline do not specify a fixed random seed, and the LLM script does not fix sampling parameters. Exact numerical reproduction is consequently not guaranteed. The historical forecasting model uses the TensorFlow 1.x graph API; exact historical PyKEEN and PyTorch versions have not been established.

## 5. Code provenance and release scope

The original RSR implementation is available from [Feng et al.'s Temporal Relational Stock Ranking repository](https://github.com/fulifeng/Temporal_Relational_Stock_Ranking), which identifies its licence as GNU Affero General Public License v3.0 (AGPL-3.0). The KG-specific extension is described in Section 3 without distributing the adapted forecasting source code.

The complete adapted RSR implementation is not redistributed in this repository. No additional software licence is granted for the authors' materials in this repository. Applicable third-party licence terms and copyright notices remain in effect. TEJ data access and redistribution are governed separately by the applicable data licence.

The embedding workflow uses [PyKEEN](https://github.com/pykeen/pykeen); the library implementation is not reproduced in this repository.

This repository provides selected implementation materials, not a complete end-to-end reproduction package. It does not contain the licensed TEJ datasets, complete data preprocessing and alignment scripts, full forecasting implementation, or all experimental execution scripts. Data access and restrictions are described in [`data/README.md`](data/README.md). No redistribution permission for TEJ data is implied.

## References

- Feng F, He X, Wang X, Luo C, Liu Y, Chua T-S (2019). Temporal relational ranking for stock prediction. *ACM Transactions on Information Systems* 37(2), 1–30. [Implementation](https://github.com/fulifeng/Temporal_Relational_Stock_Ranking).
- Ali M, Berrendorf M, Hoyt CT, Vermue L, Sharifzadeh S, Tresp V, Lehmann J (2021). PyKEEN 1.0: A Python library for training and evaluating knowledge graph embeddings. *Journal of Machine Learning Research* 22(82), 1–6. [Implementation](https://github.com/pykeen/pykeen).
