# Anonymous Code for NeurIPS 2026 Submission

This repository accompanies the anonymized submission
*"Speaker Cues, Response Contracts, and Transcript Correction in
Spoken-Memory Question Answering"*.

It contains the experiment code for the amended reader study, the
reviewer-requested controls, and the transcript-correction protocol.
Results and the frozen input manifests are described in the paper
(Appendices on the amended protocol, source revision and reproducibility).

## Layout

- `code/`  -- experiment drivers for the reader campaign, ranking/presentation
  ablations, the binding probe, the correction ladder, and the raw-ASR control.
- `speechlab/` -- shared library (audio, ASR confidence, retrieval, SIP capture,
  evaluation and device helpers) imported by `code/`.
- `configs/` -- JSON run configurations.
- `vendor/` -- vendored third-party resources used by the pipeline.

## Requirements

Install from the pinned requirements file, then the local package:

```bash
python -m pip install -r requirements-local.lock.txt
python -m pip install -e .
```

Pinned model revisions (Qwen2.5-1.5B/7B-Instruct, Whisper-small, ECAPA-TDNN)
and the frozen data manifests are enumerated in the paper's reproducibility
appendix. Model weights and dataset archives are **not** included in this
repository; they must be fetched from their public sources at the pinned
revisions.

## Reproducibility

The paper reports descriptive group-bootstrap intervals (2,000 resamples,
seed 42, sorted indices 49 and 1,949). All planned cells, both decoding modes,
unfavorable differences and failures are retained in the tables.

## Anonymity

This repository is an anonymized release for double-blind review. It contains
no author names, affiliations, or machine-local paths.
