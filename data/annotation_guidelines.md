# Human Annotation Guidelines — Hindi & Hinglish Sentiment Analysis (UCS551)

**Classes:** `Positive`, `Negative`, `Neutral`  
**Important Rule:** No LLM or automated model may assign final human ground-truth labels.

## 1. Label Definitions

- **Positive:** Expresses praise, enjoyment, gratitude, excitement, agreement, approval, or warm emotion (*e.g., "bahut mast video hai", "बहुत बढ़िया", "superb recipe 🔥"*).
- **Negative:** Expresses criticism, anger, disappointment, complaint, frustration, rejection, or insult (*e.g., "bekar time waste", "बिल्कुल पसंद नहीं आया", "nahi chal raha hai bakwas"*).
- **Neutral:** Factual statements, timestamps, recipe/ingredient questions, requests without polarity, or balanced comments with no clear positive or negative stance (*e.g., "jeera kab dalna hai?", "वीडियो 10 मिनट का है"*).

## 2. Handling Tricky Linguistic Cases

1. **Negations (`nahi`, `nhi`, `नहीं`, `mat`, `not`):** Read the negated phrase as a whole. *"accha nahi laga"* = **Negative**; *"kharab nahi tha"* = **Positive** or **Neutral** depending on tone.
2. **Sarcasm / Mockery:** Label based on the **intended** sentiment, not surface words (*e.g., "waah kya acting hai 🙄"* mocking bad acting = **Negative**).
3. **Emojis:** Interpret emojis in context. 😂/🤣 can express genuine amusement (**Positive**) or mockery (**Negative**). 😢 can express sadness (**Negative**) or emotional goosebumps (**Positive**).
4. **Mixed Sentiment:** If one polarity clearly dominates, choose it. If positive and negative remarks are equally balanced, choose **Neutral**.
5. **Short / Ambiguous Comments:** Do not guess aggressively; if polarity is genuinely unclear without video context, mark **Neutral** and add a short note.

## 3. Blind Dual-Annotator Workflow

1. Launch the annotation interface: `streamlit run app.py` → open **Annotation Tool** in the sidebar (`pages/1_Annotation_Tool.py`).
2. Annotator 1 and Annotator 2 work **independently** (randomized orders, other annotator's decisions hidden).
3. Both annotators export progress to `data/annotation_progress/annotator_1_labels.csv` and `annotator_2_labels.csv`.
4. The **Adjudication & Cohen's Kappa** tab flags disagreements and calculates exact Cohen's Kappa: $\kappa = \frac{p_o - p_e}{1 - p_e}$.
5. Resolve disagreements via discussion and record `final_adjudicated_label` in the merged CSV.
6. Keep human labels strictly tagged as `label_source = human_annotated`.
