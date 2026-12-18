# Data availability and input preparation

This document accompanies the study *Does relational information offer incremental predictive value? Evidence from corporate governance and LLM-derived business relations* by Patrick Puiyui Choy and Szu-Hao Huang.

## 1. Data source and access restrictions

The data supporting this study are obtained from Taiwan Economic Journal (TEJ) databases. Access is subject to TEJ's licensing restrictions. Researchers interested in obtaining the underlying data should contact TEJ and obtain the appropriate licence or permission.

Official TEJ website: <https://www.tejwin.com/en/>

No proprietary TEJ datasets are distributed in this repository. Raw records, cleaned extracts, company descriptions and derived artifacts (including triples, entity mappings and embeddings) should not be redistributed unless the applicable licence or permission allows it. Access to this repository does not confer access rights to TEJ data.

## 2. Data categories

The manuscript describes 475 Taiwan-listed firms with complete data from 2 January 2013 to 30 December 2022. The forecasting analysis is conducted separately for Electronic Components, Chemical, Ceramic & Glass, Shipping and Opto-Electronics.

| Data category | Required information | Role in the study |
| --- | --- | --- |
| Daily market data | Stock identifier, trading date, closing price | Sequential market features and return targets |
| Corporate governance | Stock and shareholder identifiers, governance roles, control categories, corporate-group identifiers, observation month | Explicit RSR relations and structured KG triples |
| Fund holdings | Fund identifier, investment security identifier, observation month | Fund-ownership triples in the available KG preprocessing implementation |
| Company descriptions | Stock identifier, company name, business description | LLM-derived business relations |
| Industry classification | Stock identifier, industry classification and relevant observation dates | Industry-specific forecasting universes and embedding selection |

These are research input categories, not a catalogue of official TEJ product or API field names. The precise database subscription, extraction parameters and historical input files are not supplied here.

## 3. Market data and temporal alignment

The manuscript describes min–max normalised closing prices, 5-, 10-, 20- and 30-day moving averages, and return ratios following Feng et al. (2019). Each rolling five-year window consists of three training years, one validation year and one testing year, advancing by one year. The six test years are 2017–2022. Refer to the manuscript and the [upstream RSR implementation](https://github.com/fulifeng/Temporal_Relational_Stock_Ranking) for the forecasting framework.

Relational snapshots are associated with June of the final training year (2015–2020 for the six reported windows). For example, the 2013–2015 training period is associated with June 2015, followed by validation in 2016 and testing in 2017. The available preprocessing implementation also contains June 2021 processing; this does not imply an additional reported test year.

Historical availability must be established using the underlying source records and disclosure dates, not merely their observation labels. The available preprocessing code filters governance and fund records by June observation month but reuses a common LLM-derived business-relation JSON file across snapshots. The historical availability of the underlying business descriptions must be verified separately; reuse of the file alone does not establish point-in-time availability.

## 4. Inputs for LLM relation extraction

[`../LLMAKG_script.py`](../LLMAKG_script.py) reads a CSV with the following exact column headers:

| Column | Meaning |
| --- | --- |
| `TICKER SYMBOL` | Company identifier |
| `COMPANY NAME` | Company name |
| `BUSINESS DESCRIPT - EXTENDED` | Business description used in prompting |

Illustrative synthetic input (not a TEJ record):

```csv
TICKER SYMBOL,COMPANY NAME,BUSINESS DESCRIPT - EXTENDED
TEST001,Example Company,Manufactures industrial sensors.
```

Run from the repository root with a locally available Ollama model:

```bash
python LLMAKG_script.py --input_csv companies.csv --output_keywords keywords.json --output_relations relations.json
```

The generated relation JSON is keyed by company identifier and contains relation objects with `subject`, `relation` and `object` fields. The available graph preprocessing implementation uses the company identifier as the triple head, the `relation` field as the relation label and the `object` field as the tail.

## 5. Knowledge graph preparation

The following describes the available historical preprocessing implementation, which is not included in this selected-code repository. The field labels below are the labels expected by that script, not verified official TEJ data dictionary entries.

| Input | Relevant fields in the available implementation |
| --- | --- |
| Preprocessed shareholder records | `公司` (company), `持股人代碼` (shareholder ID), `持股人集團名` (shareholder group), `控制別` (control category), `身份別` (role), `年月` (observation month) |
| Fund holding records | `基金名稱` (fund identifier), `投資證券代碼` (investment security identifier), `年月` (observation month); the script also reads `簡稱`, `類型` and `公會分類` |
| Listed-company classification | `COID`, `MDATE`, `MKT`, industry classification fields including `TEJINM2_C` |
| LLM relations | Company-keyed JSON containing relation and object fields |

The available script converts identifiers to strings, removes spaces from relevant governance fields, separates combined chairman/director and president roles, filters monthly records to June snapshots and removes missing values from several governance triple categories. It parses fund holding security identifiers and excludes entries containing `TT99`. It then combines shareholding, role, control, group representation, fund ownership and LLM relation triples. Industry classification is used for additional analysis rather than appended as an active triple category in the supplied construction block.

The combined triples are exported as a headerless, tab-separated text file in head–relation–tail order. The adopted historical implementation randomly shuffles the triples and divides them into nominal 90% training and 10% testing subsets.

The embedding notebook [`../pykEmb_TempRelRankKG.ipynb`](../pykEmb_TempRelRankKG.ipynb) expects the following files relative to its working directory (June 2020 shown as an example):

```text
202006/
    train2id_HRCRFL_pyk.txt
    test2id_HRCRFL_pyk.txt
```

Despite their filenames, these files contain entity and relation labels, not a required preassigned integer ID schema. Synthetic example of the tab-separated format (not a TEJ record):

```text
TEST001	manufactures	industrial_sensors
TEST002	ownByFund	EXAMPLE_FUND
```

The testing factory shares the training entity and relation mappings, so unseen labels may be excluded from the effective evaluation set. The triple split is separate from the chronological financial forecasting split. The embedding objective is representation learning for forecasting rather than missing-link prediction.

## 6. Company embedding inputs for forecasting

The notebook exports an entity-to-ID mapping and an entity embedding matrix. These outputs include all graph entities, not only listed companies. For each industry-specific forecasting universe, select company rows using the entity mapping and order them exactly as the market and governance inputs. Preserve stock identifiers as strings and explicitly resolve missing or ambiguous matches before exporting.

The historical forecasting implementation expects a NumPy array with shape `(N, D)`, where `N` is the number of stocks and `D` is the embedding dimension. Its filename convention, relative to the forecasting working directory, is:

```text
../data/20YY06/kg_emb_HRCRFL_<MODEL>_<D>D_ind<INDUSTRY>.npy
```

Company selection, ticker alignment and the conversion to industry-specific NumPy arrays are intermediate preprocessing requirements; the released notebook does not implement the entire historical transformation. Matching dimensions alone cannot establish correct row alignment.

## 7. Scope of the supporting materials

This repository provides selected implementation components and input documentation, not a complete end-to-end reproduction package. It does not provide the licensed source records, full preprocessing pipeline, historical ticker lists, prepared market and relation arrays, trained embeddings or full forecasting execution code. Exact historical dataset versions, point-in-time availability and intermediate alignment have not been independently verified in preparing this release.

See [`../MODEL_IMPLEMENTATION.md`](../MODEL_IMPLEMENTATION.md) for the implementation workflow, third-party code provenance and reproducibility considerations. Requests for restricted materials remain subject to the relevant data licence, permissions and applicable editorial requirements.
