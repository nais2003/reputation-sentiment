"""Streamlit dashboard: sentiment prediction and company reputation analysis.

    streamlit run app.py
"""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from src import config
from src.data_loader import detect_company_column, detect_text_column, read_table
from src.predict import load_model, predict
from src.reputation import overall_summary, reputation_table

POS_COLOR, NEG_COLOR = "#257de0", "#ec4647"
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MAX_ROWS = 200_000  # protects laptop RAM when someone uploads a huge file

st.set_page_config(page_title="Company Reputation Analysis", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def get_metrics():
    if config.METRICS_PATH.exists():
        return json.loads(config.METRICS_PATH.read_text())
    return None


@st.cache_data(show_spinner="Scoring reviews...")
def score_reviews(texts: tuple[str, ...]) -> pd.DataFrame:
    return predict(list(texts), model=get_model())


def sentiment_badge(label: str, confidence: float) -> None:
    color = POS_COLOR if label == "Positive" else NEG_COLOR
    sign = "+1" if label == "Positive" else "-1"
    st.markdown(
        f"<div style='padding:14px 18px;border-radius:8px;border-left:6px solid {color};"
        f"background:rgba(127,127,127,0.08)'><span style='font-size:1.4rem;font-weight:600'>"
        f"{label} ({sign})</span><br><span style='opacity:.75'>Confidence {confidence:.1%}"
        f"</span></div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
st.title("📊 Company Reputation Analysis")
st.caption("Sentiment classification of customer reviews: +1 Positive / -1 Negative. "
           "TF-IDF + scikit-learn, runs entirely on CPU.")

if not config.BEST_MODEL_PATH.exists():
    st.error("No trained model found. Train one first:\n\n"
             "`python -m src.train --data data/your_reviews.csv`")
    st.stop()

metrics = get_metrics()
if metrics:
    st.sidebar.subheader("Deployed model")
    best = metrics["best_model"]
    t = metrics["models"][best]["test"]
    st.sidebar.markdown(f"**{best}**")
    st.sidebar.metric("Test accuracy", f"{t['accuracy']:.1%}")
    st.sidebar.metric("Test F1-score", f"{t['f1']:.1%}")
    st.sidebar.caption(f"Trained on {metrics['n_train']:,} reviews, "
                       f"vocabulary {metrics['vocabulary_size']:,} terms.")

tab_predict, tab_reputation, tab_models = st.tabs(
    ["🔍 Predict a review", "🏢 Company reputation", "📈 Model performance"])

# --------------------------------------------------------------------------- #
# Tab 1: single / multiple review prediction
# --------------------------------------------------------------------------- #
with tab_predict:
    st.subheader("Classify customer reviews")
    examples = {
        "(type your own)": "",
        "Positive example": "The support team was fast and incredibly helpful, great company!",
        "Negative example": "Terrible service, my refund took two months and nobody answered.",
        "Negation example": "The product was not bad at all, I would buy it again.",
    }
    choice = st.selectbox("Start from an example", list(examples))
    text = st.text_area("Review text (one review per line to score several)",
                        value=examples[choice], height=140)
    if st.button("Analyse sentiment", type="primary") and text.strip():
        lines = [l for l in text.splitlines() if l.strip()]
        res = predict(lines, model=get_model())
        if len(res) == 1:
            sentiment_badge(res.sentiment[0], res.confidence[0])
        else:
            st.dataframe(res[["text", "prediction", "sentiment", "confidence"]],
                         width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
# Tab 2: company reputation from a file of reviews
# --------------------------------------------------------------------------- #
with tab_reputation:
    st.subheader("Reputation analysis from a batch of reviews")
    upload = st.file_uploader("Upload reviews (CSV, Excel or JSON)",
                              type=["csv", "tsv", "txt", "xlsx", "xls", "json"])
    sample = config.DATA_DIR / "sample_reviews.csv"
    use_sample = upload is None and sample.exists() and st.checkbox(
        "Use the bundled demo file (synthetic data)", value=True)

    df = None
    if upload is not None:
        suffix = "." + upload.name.rsplit(".", 1)[-1]
        tmp = config.DATA_DIR / f"_upload{suffix}"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_bytes(upload.getvalue())
        df = read_table(tmp)
        tmp.unlink(missing_ok=True)
    elif use_sample:
        df = read_table(sample)

    if df is not None:
        if len(df) > MAX_ROWS:
            st.warning(f"File has {len(df):,} rows; analysing the first {MAX_ROWS:,}.")
            df = df.head(MAX_ROWS)
        cols = list(df.columns)
        text_guess = detect_text_column(df)
        company_guess = detect_company_column(df, [text_guess])
        c1, c2 = st.columns(2)
        text_col = c1.selectbox("Review text column", cols, index=cols.index(text_guess))
        company_options = ["(none: analyse as one company)"] + cols
        company_col = c2.selectbox(
            "Company column", company_options,
            index=company_options.index(company_guess) if company_guess else 0)

        res = score_reviews(tuple(df[text_col].fillna("").astype(str)))
        df = df.reset_index(drop=True)
        # "predicted_" prefix so an existing label column in the file is never overwritten.
        df["predicted_label"] = res["prediction"]
        df["predicted_sentiment"] = res["sentiment"]
        df["confidence"] = res["confidence"]

        summary = overall_summary(df["predicted_label"])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Reviews analysed", f"{summary['reviews']:,}")
        k2.metric("Positive", f"{summary['positive'] / max(summary['reviews'], 1):.1%}")
        k3.metric("Negative", f"{summary['negative'] / max(summary['reviews'], 1):.1%}")
        k4.metric("Reputation score", f"{summary['reputation_score']:+.1f}",
                  help="Net sentiment: %positive minus %negative, from -100 to +100.")

        if company_col != "(none: analyse as one company)":
            min_reviews = st.slider("Minimum reviews per company", 1, 50, 5)
            table = reputation_table(df, company_col=company_col,
                                     sentiment_col="predicted_label", min_reviews=min_reviews)
            if table.empty:
                st.info("No company has that many reviews.")
            else:
                # Diverging bar: negatives extend left, positives right.
                long = pd.concat([
                    table.assign(sentiment="Positive", share=table["positive_pct"]),
                    table.assign(sentiment="Negative", share=-table["negative_pct"]),
                ])
                order = table[company_col].tolist()
                chart = alt.Chart(long).mark_bar(cornerRadius=3).encode(
                    y=alt.Y(f"{company_col}:N", sort=order, title=None,
                            axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                    x=alt.X("share:Q", title="% of reviews (negative ← | → positive)",
                            scale=alt.Scale(domain=[-100, 100])),
                    color=alt.Color("sentiment:N", title=None,
                                    scale=alt.Scale(domain=["Positive", "Negative"],
                                                    range=[POS_COLOR, NEG_COLOR]),
                                    legend=alt.Legend(orient="top")),
                    tooltip=[alt.Tooltip(f"{company_col}:N", title="Company"),
                             "sentiment:N",
                             alt.Tooltip("positive_pct:Q", title="% positive"),
                             alt.Tooltip("negative_pct:Q", title="% negative"),
                             alt.Tooltip("reputation_score:Q", title="Score"),
                             alt.Tooltip("reviews:Q", title="Reviews")],
                ).properties(height=max(240, 42 * len(table)))
                st.altair_chart(chart, width="stretch")
                st.dataframe(table, width="stretch", hide_index=True)

        with st.expander("Most confident negative reviews (what hurts the reputation)"):
            worst = df[df["predicted_label"] == config.NEGATIVE].nlargest(10, "confidence")
            st.dataframe(worst[[text_col, "confidence"]], width="stretch",
                         hide_index=True)
        st.download_button("Download predictions (CSV)", df.to_csv(index=False).encode(),
                           "predictions.csv", "text/csv")

# --------------------------------------------------------------------------- #
# Tab 3: model comparison
# --------------------------------------------------------------------------- #
with tab_models:
    if not metrics:
        st.info("Run training to generate reports/metrics.json.")
    else:
        st.subheader("Model comparison")
        st.caption(f"Selected by {metrics['selection_metric']}. "
                   f"Test set: {metrics['n_test']:,} held-out reviews.")
        rows = []
        for name, r in metrics["models"].items():
            t = r["test"]
            rows.append({"Model": name, "CV macro-F1": r["cv_f1_mean"],
                         "Accuracy": t["accuracy"], "Precision": t["precision"],
                         "Recall": t["recall"], "F1-score": t["f1"],
                         "Train time (s)": r["train_seconds"]})
        table = pd.DataFrame(rows).sort_values("CV macro-F1", ascending=False)
        st.dataframe(table.style.format({c: "{:.4f}" for c in table.columns[1:-1]}
                                        | {"Train time (s)": "{:.1f}"})
                     .highlight_max(subset=["CV macro-F1", "F1-score"], color="#d6e6fa"),
                     width="stretch", hide_index=True)

        long = table.melt(id_vars="Model", value_vars=["Accuracy", "Precision",
                                                       "Recall", "F1-score"],
                          var_name="Metric", value_name="Score")
        lo = max(0.0, long["Score"].min() - 0.05)
        long["Base"] = lo  # bars start at the axis minimum so small gaps stay visible
        bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Metric:N", title=None,
                    sort=["Accuracy", "Precision", "Recall", "F1-score"]),
            yOffset=alt.YOffset("Model:N", sort=list(metrics["models"])),
            x=alt.X("Score:Q", scale=alt.Scale(domain=[lo, 1.0], zero=False),
                    title="Test-set score"),
            x2="Base:Q",
            color=alt.Color("Model:N", scale=alt.Scale(domain=list(metrics["models"]),
                                                       range=MODEL_COLORS),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
        ).properties(height=380)
        st.altair_chart(bars, width="stretch")

        st.subheader("Confusion matrices (test set)")
        cols = st.columns(2) + st.columns(2)
        for col, name in zip(cols, metrics["models"]):
            img = config.FIGURES_DIR / f"cm_{name.lower().replace(' ', '_')}.png"
            if img.exists():
                col.image(str(img), caption=name, width="stretch")

        if metrics.get("top_terms"):
            st.subheader(f"Most influential terms ({metrics['best_model']})")
            c1, c2 = st.columns(2)
            c1.markdown("**Push towards Positive (+1)**")
            c1.dataframe(pd.DataFrame(metrics["top_terms"]["positive"],
                                      columns=["term", "weight"]), hide_index=True)
            c2.markdown("**Push towards Negative (-1)**")
            c2.dataframe(pd.DataFrame(metrics["top_terms"]["negative"],
                                      columns=["term", "weight"]), hide_index=True)
