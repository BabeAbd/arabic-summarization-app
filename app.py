# ============================================================
# Arabic Summarization Studio (Streamlit)
# Extractive TF-IDF  vs  Abstractive mT5 (HF: babeabd/mt5-arasum)
# ============================================================

import time
import re
import numpy as np
import streamlit as st

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.feature_extraction.text import TfidfVectorizer

# =========================
# STREAMLIT PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Arabic Summarization Studio",
    page_icon="📰",
    layout="wide",
)

# =========================
# STYLE (CSS)
# =========================
CUSTOM_CSS = """
<style>
.stApp {
  background: linear-gradient(135deg, #0b1220 0%, #111827 100%);
  color: #e5e7eb;
}
h1, h2, h3, h4 { color: #f9fafb !important; }
.small-muted { color: rgba(229,231,235,0.75); font-size: 0.95rem; }
.card {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 16px;
  padding: 16px;
  margin-bottom: 16px;
}
.badge {
  display:inline-block;
  padding: 6px 10px;
  border-radius: 999px;
  font-size: 0.85rem;
  border: 1px solid rgba(255,255,255,0.16);
  background: rgba(255,255,255,0.06);
  margin-right: 8px;
}
hr { border: none; border-top: 1px solid rgba(255,255,255,0.10); margin: 10px 0 14px; }
.stButton>button {
  border-radius: 14px;
  border: 1px solid rgba(255,255,255,0.14);
  background: linear-gradient(135deg, rgba(16,185,129,0.35), rgba(59,130,246,0.30));
  color: #f9fafb;
  padding: 0.7rem 1.0rem;
  font-weight: 700;
}
.stButton>button:hover {
  border: 1px solid rgba(255,255,255,0.24);
  filter: brightness(1.06);
}
.codebox {
  background: rgba(0,0,0,0.25);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 12px;
  padding: 12px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  font-size: 0.9rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =========================
# HELPERS
# =========================
def preprocess_arabic_for_tfidf(text: str) -> str:
    """Prétraitement léger pour TF-IDF (OK de normaliser un peu)."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("ؤ", "ء", text)
    text = re.sub("ئ", "ء", text)
    # IMPORTANT: ne pas remplacer "ة" par "ه" pour éviter de trop dégrader
    text = re.sub(r"[^\w\u0600-\u06FF\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def split_sentences_ar(text: str):
    return [s.strip() for s in re.split(r"[.!؟\n]+", str(text)) if s.strip()]

# =========================
# TF-IDF (SAFE)
# =========================
@st.cache_resource
def fit_tfidf(corpus_texts):
    corpus_texts = [str(t).strip() for t in corpus_texts if str(t).strip()]
    if len(corpus_texts) == 0:
        corpus_texts = ["هذا نص عربي للتجربة"]

    # S'adapter à corpus petit => éviter l'erreur "After pruning..."
    if len(corpus_texts) < 10:
        min_df, max_df = 1, 1.0
    else:
        min_df, max_df = 2, 0.90

    vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b[\u0600-\u06FF]{2,}\b",
        min_df=min_df,
        max_df=max_df,
        max_features=30000
    )

    try:
        vec.fit(corpus_texts)
    except ValueError:
        # fallback ultra safe
        vec = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\b[\u0600-\u06FF]{2,}\b",
            min_df=1,
            max_df=1.0
        )
        vec.fit(corpus_texts)

    return vec

def tfidf_extractive_summary(article_text: str, vectorizer, max_sentences: int = 3) -> str:
    sents = split_sentences_ar(article_text)
    if not sents:
        return ""
    clean_sents = [preprocess_arabic_for_tfidf(s) for s in sents]
    X = vectorizer.transform(clean_sents)
    scores = np.asarray(X.mean(axis=1)).ravel()
    best = sorted(scores.argsort()[::-1][:max_sentences])
    return " ".join([sents[i] for i in best])

# =========================
# LOAD mT5 FROM HUGGING FACE (ONLINE)
# =========================
HF_MODEL_ID = "babeabd/mt5-arasum"

@st.cache_resource
def load_mt5_from_hf():
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(HF_MODEL_ID)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return tokenizer, model

def mt5_abstractive_summary(article_text: str, tokenizer, model,
                           max_new_tokens=180, num_beams=6,
                           no_repeat_ngram_size=2, repetition_penalty=1.2,
                           length_penalty=1.4):
    # IMPORTANT: pour mT5, garder le texte proche de l'original
    text = article_text.strip()
    if not text:
        return ""

    inputs = tokenizer(
        "summarize: " + text,
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )

    device = model.get_input_embeddings().weight.device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=no_repeat_ngram_size if no_repeat_ngram_size > 0 else None,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            early_stopping=True
        )

    return tokenizer.decode(out[0], skip_special_tokens=True)

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown("### mT5 (Online)")
    st.write("Model:", f"`{HF_MODEL_ID}`")
    beams = st.slider("Beams", 1, 8, 6)
    max_new = st.slider("Max new tokens", 40, 260, 180, step=10)
    no_rep = st.slider("No repeat ngram size", 0, 6, 2)
    rep_pen = st.slider("Repetition penalty", 1.0, 1.6, 1.2, step=0.05)
    len_pen = st.slider("Length penalty", 0.8, 2.0, 1.4, step=0.05)

    st.markdown("---")
    st.markdown("### TF-IDF")
    max_sents = st.slider("Sentences (extractive)", 1, 6, 3)

    st.markdown("---")
    st.markdown("### Runtime")
    st.write("GPU available:", "✅" if torch.cuda.is_available() else "❌")
    st.caption("mT5 peut être plus lent sur CPU (normal).")

# =========================
# HEADER
# =========================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("## 📰 Arabic Summarization Studio")
st.markdown(
    "<span class='badge'>Extractive TF-IDF</span>"
    "<span class='badge'>Abstractive mT5 (Fine-tuned)</span>"
    "<span class='badge'>Online Model</span>",
    unsafe_allow_html=True
)
st.markdown(
    "<div class='small-muted'>Paste an Arabic <b>news</b> article and generate summaries. "
    "TF-IDF selects key sentences; mT5 generates a new summary.</div>",
    unsafe_allow_html=True
)
st.markdown("</div>", unsafe_allow_html=True)

# =========================
# INPUT
# =========================
st.markdown("<div class='card'>", unsafe_allow_html=True)
article = st.text_area(
    "Paste an Arabic article:",
    height=220,
    placeholder="مثال: أعلنت وزارة الصحة اليوم تسجيل ...",
)
st.markdown("</div>", unsafe_allow_html=True)

# =========================
# TF-IDF fallback corpus
# =========================
fallback_corpus = [
    "الاخبار العربية تغطي السياسة والرياضة والاقتصاد",
    "ملخصات النصوص تساعد على فهم المحتوى بسرعة",
    "الذكاء الاصطناعي يستخدم في معالجة اللغة الطبيعية",
    "شهدت الاسواق ارتفاعا في اسعار النفط",
    "حقق الفريق فوزا مهما في المباراة النهائية",
    "اعلن رئيس الحكومة عن اصلاحات جديدة",
    "ارتفعت نسبة التضخم بسبب ارتفاع الاسعار",
    "تستمر المفاوضات السياسية بين الاطراف",
    "تشير التقارير الى تحسن النمو الاقتصادي",
    "تطورات جديدة في العلاقات الدولية"
]
vectorizer = fit_tfidf(fallback_corpus)

# =========================
# ACTION BUTTONS
# =========================
btn1, btn2, btn3 = st.columns([1, 1, 1])

with btn1:
    do_ext = st.button("🧩 Generate TF-IDF (Extractive)")
with btn2:
    do_abs = st.button("🤖 Generate mT5 (Abstractive)")
with btn3:
    do_both = st.button("✨ Generate Both")

# =========================
# OUTPUTS
# =========================
col1, col2 = st.columns(2)

if "ext_summary" not in st.session_state:
    st.session_state["ext_summary"] = ""
if "abs_summary" not in st.session_state:
    st.session_state["abs_summary"] = ""

# ---- Extractive
if do_ext or do_both:
    with col1:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("TF-IDF Extractive Summary")
        if not article.strip():
            st.warning("Colle d'abord un article.")
        else:
            t0 = time.time()
            s_ext = tfidf_extractive_summary(article, vectorizer, max_sentences=max_sents)
            t1 = time.time()
            st.metric("Time (sec)", f"{t1 - t0:.3f}")
            st.write(s_ext)
            st.session_state["ext_summary"] = s_ext
        st.markdown("</div>", unsafe_allow_html=True)

# ---- Abstractive
if do_abs or do_both:
    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("mT5 Abstractive Summary (Online)")
        if not article.strip():
            st.warning("Colle d'abord un article.")
        else:
            try:
                with st.spinner("Loading mT5 from Hugging Face and generating..."):
                    tokenizer, model = load_mt5_from_hf()
                    t0 = time.time()
                    s_abs = mt5_abstractive_summary(
                        article,
                        tokenizer,
                        model,
                        max_new_tokens=max_new,
                        num_beams=beams,
                        no_repeat_ngram_size=no_rep,
                        repetition_penalty=rep_pen,
                        length_penalty=len_pen
                    )
                    t1 = time.time()

                st.metric("Time (sec)", f"{t1 - t0:.3f}")
                st.write(s_abs)
                st.session_state["abs_summary"] = s_abs

            except Exception as e:
                st.error(f"Abstractive failed: {e}")
                st.markdown(
                    "<div class='small-muted'>Tip: Streamlit Cloud runs on CPU. "
                    "Try smaller max_new_tokens if it is slow.</div>",
                    unsafe_allow_html=True
                )
        st.markdown("</div>", unsafe_allow_html=True)

# =========================
# LAST OUTPUTS SECTION
# =========================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("### 🔎 Last outputs (saved)")
cA, cB = st.columns(2)
with cA:
    st.markdown("**TF-IDF Extractive**")
    st.write(st.session_state.get("ext_summary", "—") or "—")
with cB:
    st.markdown("**mT5 Abstractive**")
    st.write(st.session_state.get("abs_summary", "—") or "—")

st.markdown("<hr/>", unsafe_allow_html=True)
st.markdown(
    "<div class='small-muted'>Tip: For best results, test with <b>Arabic news articles</b> "
    "(politics, economy, sports). Long legal/opinion texts may cause the model to focus on the introduction.</div>",
    unsafe_allow_html=True
)
st.markdown("</div>", unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.caption("© Arabic Summarization Studio — TF-IDF vs mT5 (Fine-tuned) • Demo app")
