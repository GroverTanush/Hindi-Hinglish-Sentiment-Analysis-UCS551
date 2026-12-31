# Annotation Guidelines — Own Hindi–Hinglish YouTube Collection

**Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`  
**Note:** Project authorship does **not** imply annotation authorship. Annotator identities are recorded separately and truthfully using anonymized codes and explicit `annotator_type` (`human` or `ai`).

## Permitted Labels (4 Classes)

| Label | Definition |
|---|---|
| **Positive** | Praise, satisfaction, excitement, appreciation, or favourable sentiment toward the video/topic. |
| **Negative** | Criticism, disappointment, anger, dissatisfaction, dislike, or unfavourable sentiment. |
| **Neutral** | Factual statements and questions without clearly expressed positive or negative sentiment. |
| **Exclude** | Spam, unusable/unintelligible text, irrelevant promotion, and duplicate records. |

## Illustrative Edge-Case Examples *(Synthetic illustrations ONLY — NOT real collected comments)*

| Case | Illustrative Example *(NOT collected data)* | Recommended Label | Rationale |
|---|---|---|---|
| **Sarcasm** | *"Wah kya editing hai, aankhein dard ho gayi 😂"* | **Negative** | Literal praise word *"wah"* inverted by complaint *"aankhein dard ho gayi"*. |
| **Negation** | *"Video bilkul accha nahi laga"* | **Negative** | Negation *"nahi"* flips polarity of *"accha"*. |
| **Mixed positive + negative** | *"Explanation mast tha par audio bahut kharab hai"* | **Neutral** *(or dominant tone + `low_confidence`)* | Conflicting cues; note ambiguity rather than forcing extreme polarity. |
| **Question** | *"Is chapter ka part 2 kab aayega?"* | **Neutral** | Pure information request without clear sentiment. |
| **Emoji-only text** | *"🔥🔥🔥❤️❤️"* / *"👎🤮"* | **Positive** / **Negative** *(or **Exclude** if ambiguous like *"👀"*)* | Clear sentiment emojis convey polarity; ambiguous icons → `Exclude` / `low_confidence`. |
| **Timestamp-only text** | *"02:14"* | **Exclude** | No usable sentiment content. |
| **Slang** | *"Ekdam op / dhansu lecture tha bhai"* | **Positive** | Informal Indian internet praise slang (`op`, `dhansu`, `mast`, `jhakaas`). |
| **Mixed-language (Hinglish)** | *"Worth watching nahi hai, total time waste tha"* | **Negative** | Judge sentiment jointly across both Hindi and English clauses. |
| **Ambiguous comment** | *"Theek hi hai pata nahi kya bolu"* | **Neutral** + **`low_confidence`** | Weak/uncertain polarity; flag `low_confidence` rather than forcing arbitrary label. |

## Low-Confidence Handling
Never force an ambiguous or unintelligible sample into an arbitrary sentiment category. Mark uncertain borderline items with `low_confidence=True` (and a brief note) or `Exclude` when no meaningful sentiment exists.

## Mode A (Human) vs Mode B (Two-Pass AI)
- **Mode A (Human, recommended):** Primary human annotator (`H1`) labels up to 500 comments blindly (model predictions and AI labels hidden). An optional second independent human annotator (`H2`) labels an independent **100-comment overlap** for real **inter-annotator agreement (Cohen's Kappa)**.
- **Mode B (Two-Pass AI, fallback only if selected):**
  - **Pass 1:** Independent classification using these guidelines (no model predictions exposed, no keyword-rule shortcut).
  - **Pass 2:** Fresh shuffled context without Pass 1 labels (using a different model if available; otherwise labeled honestly as `repeated_pass_consistency`).
  - **Third Review:** Separate adjudication pass over disagreements recording Pass 1, Pass 2, third-review decision, reason, confidence, and final label. Unresolved uncertain items stay `Exclude` / low confidence.
  - **Mandatory Disclosure:** *"No human ground truth was established for these AI-annotated comments. Results against these labels measure model agreement with AI annotations, not verified human sentiment accuracy."* AI labels **never** enter human annotator columns.
