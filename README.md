<img src="docs/cover.svg" width="100%" alt="Smart Candidate Discovery — Redrob AI Hackathon">

# Smart Candidate Discovery

Search 100,000 profiles for Redrob’s [Senior AI Engineer role](data/job_description.md) and export a shortlist with a score and an explanation for each match.

[Open the demo](https://smart-candidate-discovery.streamlit.app/) · [Architecture](#architecture) · [Installation and setup](#installation-and-setup) · [File guide](#file-guide) · [Sample output](test_submission.csv)

## Architecture

The system does the expensive work once. It prepares a searchable index of candidate profiles and a separate table of facts about each person. At search time, it encodes the job description, retrieves nearby profiles and uses those facts to filter, rank and explain the matches.

The diagram follows the full command-line run. **3,000** is the number of neighbors requested from FAISS. **100** is the maximum number of rows in the final shortlist.

```mermaid
flowchart TD
    A[("100,000<br/>Candidate Profiles")]
    A ==> B{{"Data Validation"}}
    B --> C["Check Profile Details"]
    B --> D["Detect Suspicious Data"]
    C --> E
    D --> E

    E(["Understand Each Candidate"])
    E --> F[/"Skills & Experience"/]
    E --> G[/"Activity & Availability"/]
    E --> H[/"Eligibility"/]
    F --> I
    G --> I
    H --> I

    I(["Build Candidate Summaries"])
    I ==> J{{"AI Embedding Model"}}
    I --> K[("Candidate Details<br/>and Scores")]
    J --> L[("Vector Database<br/>FAISS")]

    M[/"Job Description"/]
    M --> N{{"Understand Job Requirements"}}
    L ==> O
    N ==> O
    O(("Semantic<br/>Search"))
    O ==> P(["3,000 Potential Matches"])

    P --> Q{"Eligible?"}
    K --> Q
    Q -->|"No"| R(["Excluded"])
    Q ==>|"Yes"| S{{"Smart Ranking"}}

    S --> T(("45%<br/>Relevance"))
    S --> U(("35%<br/>Experience"))
    S --> V(("20%<br/>Behaviour"))
    T --> W
    U --> W
    V --> W

    W(["Calculate Final Score"])
    W --> X[/"Adjust for Location,<br/>Availability & Notice Period"/]
    X ==> Y(("TOP<br/>100"))
    Y --> Z["Explain Each Match"]
    Z ==> AA[("Final Shortlist<br/>Rank · Score · Reason")]

    classDef source fill:#DBEAFE,stroke:#2563EB,color:#172554,stroke-width:3px
    classDef intelligent fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px
    classDef neutral fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1.5px
    classDef database fill:#CCFBF1,stroke:#0D9488,color:#134E4A,stroke-width:2px
    classDef search fill:#2563EB,stroke:#1E40AF,color:#FFFFFF,stroke-width:3px
    classDef highlight fill:#FEF3C7,stroke:#F59E0B,color:#78350F,stroke-width:2px
    classDef reject fill:#FEE2E2,stroke:#EF4444,color:#991B1B,stroke-width:2px
    classDef result fill:#059669,stroke:#047857,color:#FFFFFF,stroke-width:4px
    classDef final fill:#0F172A,stroke:#0F172A,color:#FFFFFF,stroke-width:3px

    class A,M source
    class B,E,I,J,N,S intelligent
    class C,D,F,G,H,X,Z neutral
    class K,L database
    class O,P search
    class Q,T,U,V,W highlight
    class R reject
    class Y result
    class AA final
```

### 1. Prepare the profiles

The [validation script](precompute/01_parse_and_validate.py) checks required fields and flags suspicious records, such as impossible employment dates. The [feature script](precompute/02_feature_engineering.py) then calculates career and activity scores and records whether a profile meets the role’s eligibility rules. Recording these decisions alongside the profile lets the ranker apply them after retrieval.

The [summary builder](precompute/03_build_narratives.py) turns each profile into text that describes the candidate’s skills and work history. Two paths branch from those summaries.

- **Search index.** `BAAI/bge-base-en-v1.5` encodes each summary as a normalized 768-dimensional vector. FAISS stores the vectors in an HNSW graph for approximate nearest-neighbor search. A NumPy array maps each position in the graph back to a candidate ID.
- **Candidate details.** A Parquet table stores the candidate IDs, scores, eligibility flags and facts used to write explanations. The ID links a search result to the right row.

### 2. Search and filter

[rank.py](rank.py) combines the Redrob role requirements with the first 1,000 characters of the supplied job description. It encodes that query on CPU with the same model used for the profiles. Changing `--jd` alone leaves the Redrob-specific preferences in place.

FAISS returns positions and distances. The ranker looks up the corresponding IDs, joins them to the Parquet table and drops unmatched entries. It then removes invalid profiles, suspected fabricated records and candidates who fail the role-specific checks.

The [Streamlit app](sandbox/app.py) uses a shorter query excerpt and requests up to 300 neighbors in full mode. The CLI requests up to 3,000. Their shortlists can differ even with the same job description.

### 3. Score eligible candidates

| Signal | Weight | What the code uses |
| --- | ---: | --- |
| Relevance | 45% | Raw distance returned by FAISS |
| Experience | 35% | Career score divided by 100, based on work history and relevant skills |
| Behaviour | 20% | Activity score divided by 100, including recency and responsiveness |

The ranker adjusts the weighted sum for location, notice period, availability and other profile signals. It limits the result to 0–1 and sorts from highest to lowest. The CLI breaks ties using career score, then behavioural score.

> **Scoring caveat.** Both bundled indexes return squared L2 distances. Smaller values mean closer matches, but the current formula adds the distance with a positive weight. That can reward a more distant profile within the retrieved pool. Treat the ordering as experimental. The score does not represent a hiring probability.

### 4. Explain and export

The CLI keeps up to 100 profiles. Templates use facts from each profile to explain the match, so the explanation step needs no hosted language model. Each CSV row contains `candidate_id`, `rank`, `score` and `reasoning`.

These counts come from running the CLI with the bundled job description and indexes.

| Stage | Sample | Full |
| --- | ---: | ---: |
| Indexed profiles | 50 | 100,000 |
| Neighbors requested | 50 | 3,000 |
| Profiles matched to metadata | 50 | 2,338 |
| After validity and anomaly checks | 35 | 1,872 |
| After role-specific filters | 24 | 1,392 |
| Rows exported | **24** | **100** |

The full run passed the checks for unique IDs, ranks, score order and score bounds. The validator runs only when there are exactly 100 rows. Assessing ranking quality would require independently judged matches.

## Installation and setup

Use **Python 3.11**, **Git** and **Git LFS**. The repository includes the prebuilt indexes and metadata, so you can run both searches without the original 100,000 raw profiles. The first uncached search downloads the BGE model from Hugging Face.

### 1. Clone the repository and fetch the indexes

```sh
git clone https://github.com/Gauravsharma2711/smart-candidate-discovery.git
cd smart-candidate-discovery
git lfs install --local
git lfs pull
git lfs ls-files
```

Check that all six files in `artifacts/` have downloaded. Each dataset needs an index, an ID map and a metadata table.

### 2. Create a Python environment

**macOS or Linux**

```sh
python3.11 -m venv venv
source venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
```

With the environment active, install the dependencies. The two extra version pins match the runs above.

```sh
python -m pip install -r requirements.txt "transformers==4.41.2" "huggingface-hub==0.36.2"
```

### 3. Run the sample

Run all commands from the repository root.

```sh
python rank.py --mode test --out sample-results.csv
```

The sample starts with 50 profiles. With the supplied inputs, 24 reach the CSV. Compare your file with the [checked-in sample](test_submission.csv).

### 4. Explore the app or run the full search

For an interactive search, launch Streamlit.

```sh
python -m streamlit run sandbox/app.py
```

Open the local URL printed in your terminal. Choose **Test Sample**, keep the prefilled job description and select **Find Candidates**. Review the explanations or download the results as a CSV.

For the full command-line search, use the 100,000-profile index.

```sh
python rank.py --mode full --jd data/job_description.md --out full-results.csv
```

Choose a fresh `--out` path for each run. Both modes default to `submission.csv`, which currently contains 24 sample rows in the repository.

## File guide

### Entry points and data

| Path | What it does |
| --- | --- |
| [rank.py](rank.py) | Loads the index, encodes the job, filters and scores profiles, then validates and writes the CSV. |
| [sandbox/app.py](sandbox/app.py) | Provides the Streamlit search form, dataset selector, result cards and CSV download. |
| [requirements.txt](requirements.txt) | Lists the Python dependencies for the search engine, data preparation and web app. |
| [data/job_description.md](data/job_description.md) | Supplies the role brief for the default CLI query. |
| [data/sample_candidates.json](data/sample_candidates.json) | Contains the 50 raw profiles used to rebuild the sample. |
| [data/sample_submission.csv](data/sample_submission.csv) | Shows the expected submission format. |
| [artifacts/](artifacts) | Holds the `.faiss` search graphs, `.npy` ID maps and `.parquet` metadata tables for both datasets. |

### Preprocessing scripts

Run these only when you want to rebuild the index. Each step reads the preceding output, except steps 4 and 5, which both read the summaries from step 3.

| Script | Output |
| --- | --- |
| [01_parse_and_validate.py](precompute/01_parse_and_validate.py) | Validated records with structural and anomaly flags. |
| [02_feature_engineering.py](precompute/02_feature_engineering.py) | Career and behavioural scores, eligibility checks and adjustment flags. |
| [03_build_narratives.py](precompute/03_build_narratives.py) | A text summary for each profile, alongside its structured fields. |
| [04_embed_and_index.py](precompute/04_embed_and_index.py) | The FAISS index and matching candidate ID array. |
| [05_build_metadata.py](precompute/05_build_metadata.py) | The Parquet table used for filtering, scoring and explanations. |

<details>
<summary><strong>Rebuild the sample index from raw profiles</strong></summary>

Run these scripts in order from the repository root. They regenerate the sample files under [artifacts](artifacts), replacing the bundled sample index, ID map and metadata.

```sh
python precompute/01_parse_and_validate.py --mode test
python precompute/02_feature_engineering.py --mode test
python precompute/03_build_narratives.py --mode test
python precompute/04_embed_and_index.py --mode test
python precompute/05_build_metadata.py --mode test
python rank.py --mode test --out rebuilt-sample.csv
```

The sample input is [data/sample_candidates.json](data/sample_candidates.json). A full rebuild requires the separate, uncompressed `data/candidates.jsonl` file and `--mode full` on each command. The raw full dataset is excluded from Git. Running a search against the bundled full index does not require it.

</details>

<details>
<summary><strong>Troubleshooting</strong></summary>

- **FAISS cannot read the index.** Run `git lfs ls-files` and `git lfs pull` from the repository root. A small text pointer in place of a `.faiss` file means the index has yet to download.
- **Windows cannot print a Unicode character.** Set `$env:PYTHONUTF8 = "1"` in PowerShell before running the CLI.
- **A different candidates file has no effect.** The ranker reads the files in `--artifacts`. Passing `--candidates` alone does not rebuild them.

</details>
