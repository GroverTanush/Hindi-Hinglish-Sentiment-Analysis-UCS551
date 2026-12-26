# Annotation Guidelines — Own Hindi–Hinglish YouTube Collection

**Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`  
**Note:** Project authorship does **not** imply annotation authorship. Annotator identities are recorded separately and truthfully using anonymized codes and explicit `annotator_type` (`human` or `ai`).

## Permitted Labels (4 Classes)

| Label | Definition | Illustrative Example *(synthetic, NOT collected comments)* |
|---|---|---|
| **Positive** | Praise, satisfaction, excitement, appreciation, or favourable sentiment toward the video/topic. | *"Bhai bahut mast samjhaya, maza aa gaya! 🔥"* |
| **Negative** | Criticism, disappointment, anger, dissatisfaction, dislike, or unfavourable sentiment. | *"Bilkul bakwas tha, time waste ho gaya 👎"* |
| **Neutral** | Factual statements, timestamps, announcements, or questions without clear polarity. | *"Is topic ka part 2 kab aayega?"* |
| **Exclude** | Spam, unusable/unintelligible text, duplicates, non-Hindi/Hinglish text, or irrelevant promotion. | *"Free followers link in bio"* |

*(All examples above are illustrative only and are NOT real collected comments.)*

## Handling Difficult Cases

1. **Negation:** Flip polarity carefully — e.g., *"accha nahi laga"* is **Negative**, not Positive.
2. **Sarcasm:** Label based on the speaker's intended meaning, not literal words (e.g., *"Wah kya editing hai, aankhein dard ho gayi"* → **Negative**). Note sarcasm in the optional `notes` field.
3. **Emojis:** Treat emojis as polarity cues alongside text (❤️, 🔥, 😂 can reinforce positivity or mark irony/sarcasm).
4. **Hinglish spelling & slang:** Accept informal spellings (`nhi`, `accha`, `bohot`, `zabardast`, `op`, `dhansu`) without penalizing style.
5. **Code-mixing:** Judge the overall comment sentiment across both Hindi and English clauses.
6. **Ambiguity:** Do **not** force unintelligible or contradictory text into a sentiment class without justification; use **Neutral** only for genuine factual/balanced statements and **Exclude** for unusable text.

## Mode A (Human) vs Mode B (AI) Separation
- **Mode A (Human, recommended):** Primary human annotator labels all 300 comments blind (model predictions and AI labels hidden). If a second independent human annotator is available, they independently label a 100-comment overlap for real **Cohen's Kappa**.
- **Mode B (AI-assisted, fallback):** An independent LLM labels the 300 comments **without** seeing project model predictions. AI labels are stored strictly in the separate `ai_label` field with provider, model, version, date, and prompt version metadata. Agreement with AI labels is **never** reported as human ground-truth accuracy.
