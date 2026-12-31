# Annotation Status — Own YouTube Comment Collection

**Last Updated:** 2026-12-26  
**Project Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`

| Item | Status | Count | Notes |
|---|---|---|---|
| YouTube Data API v3 key (`YOUTUBE_API_KEY`) | **Not configured** | — | Absent in local env and `.env` |
| Derived Metrics policy approval | **Pending** | — | Required before running live `commentThreads.list` collection |
| Raw comments collected (`private/`) | **Pending** | `0` | Target: ~1,000 usable comments across 15–25 Indian videos |
| Annotation queue (`Part_A_Train` / `Part_B_HeldOut`, 70/30 video-group split) | **Pending** | `0 / 500` | Video-group disjoint (~70% Part A / ~30% Part B) |
| Selected annotation mode (Mode A Human vs Mode B AI) | **Selected: Mode A (Human)** | — | Primary human annotator: **Tanush** (`H1`, blind mode; AI labels disabled) |
| Optional 2nd independent human annotator (100-row overlap) | **Pending confirmation** | `0 / 100` | Do not assume Krish is annotator 2 unless confirmed |
| Human labels completed | **Pending** | `0 / 500` | Zero fabricated labels |
| 100-row independent human overlap & Cohen's Kappa | **Pending** | `0 / 100` | Not computed until genuine paired human labels exist |
| Two-pass AI labels + 3rd review (if Mode B ever selected) | **Not run** | `0 / 500` | Stored strictly separately from human fields |
| 50-sample blinded quality review | **Pending** | `0 / 50` | Executed after annotation completion |
| Existing Zenodo `2841848` template (`data/annotation_template.csv`) | **Pending** | `0 / 100` | Separate ODC-BY public queue preserved from Task 1 |
