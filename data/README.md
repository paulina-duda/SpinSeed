# Data in this repository

`spinbase/*.json` and `metabolites_lists/*.tsv` are inputs to generation, not
generated datasets. They are covered by the repository licence only where the
content is original to this project.

## Third-party provenance

The SpinBase JSON files are built from HMDB peaklists by
`src/peaklists/build_spinbase.py`; each metabolite entry carries `hmdb_id` and
`source_files`. That content originates from HMDB and is subject to HMDB's own
terms of use, which are **not** granted by this repository's Apache-2.0 licence.
Confirm the current terms at <https://hmdb.ca> before redistributing these files
or using them commercially.

Raw HMDB XML is a preprocessing source and is kept outside the repository.
