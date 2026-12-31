# Consented Hindi–Hinglish Comment Survey Guide (Privacy-First Alternative)

**Authors:** Tanush Grover (`1024030666`), Krish Agrawal (`1024031155`) | **Group:** `3C51 (COE)`  
**Status:** **Ready to share — `0` real responses collected yet.** *(Never fabricate or fill in responses yourself.)*

## Why This Alternative Exists (In Simple Words)
Having a Google Cloud API key lets you *call* the YouTube Data API, but YouTube's Developer Policies and Derived Metrics Policy require explicit policy opt-in, compliance review, and strict **30-day refresh/deletion** of raw comment text. Because that audited permission is not yet approved for this project, we do **not** collect YouTube API comments or scrape YouTube web pages. Instead, this anonymous, consented survey lets classmates/friends contribute genuine Hindi and Hinglish comments legally and permanently for coursework.

## Ready-to-Use Google Form Fields (No Names, Emails, Roll Numbers, or Contacts)

1. **Consent Checkbox (Required):**  
   *"I agree that the anonymous Hindi/Hinglish comment(s) I write below may be used for the UCS551 university mini-project at Thapar Institute (training and evaluation of sentiment models, and inclusion in an academic coursework submission). I confirm I am not including my name, phone number, email, or anyone else's personal information."*
   - `[ ] Yes, I consent (Required to submit)`
2. **Anonymous Respondent Group Code (Short Answer or auto-row ID):**  
   *(Used ONLY to keep all comments from the same respondent together during the 70/30 Part A / Part B split — never a name or roll number!)*
3. **Topic Category (Dropdown):**  
   `Entertainment` / `Music` / `Gaming` / `Education` / `Technology` / `Comedy` / `Indian Lifestyle`
4. **Script Style (Multiple Choice):**  
   `Romanized Hinglish` / `Devanagari Hindi` / `Mixed Hindi-English`
5. **Your Original Comment(s) (Paragraph — ask for 3–5 short comments like a typical online reaction):**  
   *"Please write short everyday comments (positive, negative, or neutral/factual) about videos, movies, tech, study tutorials, or music in your natural Hindi/Hinglish style."*

## Important Honesty Rules
- **Never** label survey comments as "scraped from YouTube."
- **Never** write fake responses to hit the 200-comment target — report the exact real count received.
- Keep **respondent groups disjoint** when splitting (~70% of respondents → **Part A**, ~30% → **Part B** held-out).
- Save exported real responses into `data/own_collection/survey_responses_template.csv` (without any timestamps/emails if exported from Google Forms).
- After collection, run annotation (target **200**; labels: `Positive`, `Negative`, `Neutral`, `Exclude`) via **Mode A** (human, predictions hidden) or **Mode B** (two-pass AI with full disclosure).
