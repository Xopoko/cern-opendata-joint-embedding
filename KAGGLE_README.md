# CERN OpenData – All Records (JSONL dump)

**Subtitle:** Complete CERN OpenData catalogue snapshot with download URIs and metadata (Nov 2024)

**Tags:** physics, high-energy-physics, open-data, cern, particle-physics, lhc, datasets, metadata, jsonl, research

This dataset is a full JSONL dump of the CERN OpenData catalogue, harvested via the public API and sitemaps in November 2024. It includes every record type (Datasets, Documentation, Supplementaries, Glossary, Environment, Software, News) with download URIs and key metadata.

## Files

- `cern_opendata_raw.jsonl` (~4.8 GB): one JSON object per record, as returned by the CERN OpenData API (full metadata).
- `cern_opendata_slim.jsonl` (~203 MB): trimmed projection with the most useful fields for downstream analysis.

## Coverage

- Records: 81,729 unique ids (API reports ~80,037 records; the sitemap adds docs/pages not counted in the search index).
- Files referenced: 435,959
- Referenced data volume: ~34.8 TB (sum of `size` fields in metadata)
- Type breakdown: Dataset 67,566; Documentation 7,247; Supplementaries 5,766; Glossary 1,006; Environment 63; Software 55; News 26.
- Experiments (top): CMS 59,610; DELPHI 12,726; LHCb 7,274; OPERA 912; ATLAS 175; ALICE 31; TOTEM 3; Unknown 997.
- Secondary dataset types: Simulated 65,590; Derived 1,234; Collision 756.
- Run periods (datasets, top): Run2016G 42,825; Run2015C 7,040; Run2012A 2,548; Run2011A 458.
- Availability: online 53,373; partial 20,081; unknown 8,273; requested 2 (size is meaningful mainly for “online”).

## Slim schema

Each line is a JSON object with these keys:

- `id` (string): record id/slug
- `created`, `updated` (ISO8601 strings)
- `title`, `description` (strings, may be missing)
- `type` (object or string): {"primary": "Dataset|Documentation|...", "secondary": [..]}
- `accelerator`, `experiment`, `collections`, `keywords`, `pids`, `publisher`, `language`, `run_period` (various, often missing)
- `links` (list of {url, description}) – often empty
- `availability` (string or object)
- `files` (list of {key, uri, size, availability, checksum, version_id, tags})
- `distribution` (object, if present)

## Known gaps / caveats

- Many metadata fields are sparse: ~80k records lack keywords/language/links; ~66k have no files (e.g., glossary/docs pages). Use null-safe parsing.
- `created` is the portal ingestion time; it does not necessarily reflect the original publication year. The raw metadata may include `date_published` (not kept in the slim view).
- “Partial” availability usually ships without `size` values; volume sums mostly reflect “online” files.
- File sizes are metadata only; actual downloads are not included.

## Quick start

```
import pandas as pd

# Load slim (fastest)
df = pd.read_json("cern_opendata_slim.jsonl", lines=True)

# Count records by primary type
def primary(t):
    return t.get("primary") if isinstance(t, dict) else t
df["type_primary"] = df["type"].apply(primary)
print(df["type_primary"].value_counts())

# Total referenced volume in TB
df["files_size_bytes"] = df["files"].apply(lambda xs: sum((f.get("size") or 0) for f in xs)
                                           if isinstance(xs, list) else 0)
print(df["files_size_bytes"].sum() / 1024**4)
```

## License and terms

- Upstream content follows CERN Open Data portal terms; see https://opendata.cern.ch/ and referenced licenses in each record. This Kaggle dump only repackages catalogue metadata.
