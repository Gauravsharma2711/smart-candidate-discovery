<img src="docs/cover.svg" width="100%" alt="Smart Candidate Discovery — Redrob AI Hackathon">

**Smart Candidate Discovery** searches 100,000 profiles for a [Senior AI Engineer role](data/job_description.md) at Redrob. It retrieves likely matches with FAISS, filters the pool using the role’s requirements and writes a ranked CSV with a short explanation for each candidate.

[Open the Streamlit demo](https://smart-candidate-discovery.streamlit.app/) · [Inspect the sample CSV](test_submission.csv) · [Run locally](#run-locally) · [Read the ranker](rank.py)

## Follow a search

In the demo, choose **Test Sample**, keep the supplied job description and select **Find Candidates**. Compare each explanation with its score or download the shortlist as a CSV. The sample contains 50 profiles and doesn’t need the full dataset.

These counts come from running [the CLI](rank.py) with the supplied job description and both bundled indexes.

| Stage | Sample | Full |
| --- | ---: | ---: |
| Indexed profiles | 50 | 100,000 |
| Neighbors requested | 50 | 3,000 |
| Profiles matched to metadata | 50 | 2,338 |
| After validity and anomaly checks | 35 | 1,872 |
| After role-specific filters | 24 | 1,392 |
| Rows exported | **24** | **100** |

The full run passed the CSV checks for rank order, unique candidate IDs and score bounds. These counts describe one run. Measuring relevance would require independently judged matches.

## How the ranking works

1. **Index once.** The [precompute scripts](precompute) validate profiles, derive career and activity signals, and turn each profile into a short narrative. BGE encodes the narratives into 768-dimensional vectors. FAISS stores them in an HNSW index.
2. **Retrieve for each search.** The CLI encodes the job description on CPU using `BAAI/bge-base-en-v1.5`. It requests up to 3,000 neighbors and joins their IDs to the Parquet metadata.
3. **Filter and score.** The ranker removes invalid, anomalous and disqualified profiles. It combines three signals, adjusts for factors such as notice period and recent activity, then clips the score to the range 0–1.
4. **Explain and export.** [Rule-based templates](rank.py) turn profile fields into short explanations. Each row contains `candidate_id`, `rank`, `score` and `reasoning`.

| Base weight | Input | Source |
| ---: | --- | --- |
| 45% | Raw FAISS search value | [Embedding and indexing](precompute/04_embed_and_index.py) |
| 35% | Career score divided by 100 | [Experience and skills](precompute/02_feature_engineering.py) |
| 20% | Behavioral score divided by 100 | [Activity and availability](precompute/02_feature_engineering.py) |

> **Scoring caveat.** Both bundled indexes return squared L2 distances. Smaller values mean closer matches, but the CLI and Streamlit app currently add this value with a positive weight. Within the retrieved pool, that can reward a more distant profile. Treat the ordering as experimental. The score is not a probability of success.

The query and filters are tailored to the Redrob brief. Changing the job text alone leaves the original role preferences in place. The demo also searches a smaller pool than the CLI in full mode (300 neighbors versus 3,000), so their shortlists can differ.

## Run locally

Use **Python 3.11** and **Git LFS**. The repository includes prebuilt indexes, ID maps and metadata. The first uncached search downloads the BGE model from Hugging Face.

```sh
git clone https://github.com/Gauravsharma2711/smart-candidate-discovery.git
cd smart-candidate-discovery
git lfs install --local
git lfs pull
python -m venv venv
```

Activate the environment with `source venv/bin/activate` on macOS or Linux, or `.\venv\Scripts\Activate.ps1` in PowerShell. Then install the [dependencies](requirements.txt) with the transformer versions used for the runs above.

```sh
python -m pip install -r requirements.txt "transformers==4.41.2" "huggingface-hub==0.36.2"
python rank.py --mode test --out sample-results.csv
```

For the interactive app, start Streamlit from the repository root.

```sh
python -m streamlit run sandbox/app.py
```

For the full index, run the following command.

```sh
python rank.py --mode full --jd data/job_description.md --out full-results.csv
```

Use a fresh `--out` path for each run. Both modes default to `submission.csv`, and the checked-in copy contains 24 sample rows. The 100-row validator runs only when exactly 100 rows are available.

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
