# Local English and Python corpus

Run python corpus/fetch_english.py from the directory above this one.
The source is pinned by Git commit, verified per file by SHA-256, with hashes in
[dependencies_manifest.json](dependencies_manifest.json). Fetch writes local files,
not weights or repository artifacts. Rows contain a text field and provenance.

- Python 3.12 tutorial: Python Software Foundation, PSF License Version 2;
  [documentation copyright and example licence](https://docs.python.org/3.12/copyright.html).
- Selected plain algorithm examples: [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python),
  MIT licence; retain attribution and upstream notices if redistributing source.
- Only allowlisted tutorial and algorithm files are used. Files are read as plain text, never imported.
  Public evaluation prompts, references and tests are not included. Common algorithm concepts can still overlap.
- This is a tiny domain exposure experiment, not broad pretraining. At the pinned revision:
  229 chunks, 208,564 prose-source and 49,151 code-source characters; tutorial chunks themselves may contain snippets.
