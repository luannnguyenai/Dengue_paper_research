# Public release checklist

Before making this repository public:

- confirm the target conference permits a public code repository during review;
- if review is double-blind, keep the repository private or anonymous;
- verify that `data/raw/`, `data/converted/`, and `artifacts/` are not staged by Git;
- run `git status --ignored` and inspect every tracked file for patient-level information;
- add the final software license after all authors/institutions agree on licensing;
- add `CITATION.cff` only after de-anonymization and the final author list is fixed;
- replace manuscript placeholders for ethics/IRB approval with the approved institutional wording;
- tag the exact commit used for the submitted manuscript.
