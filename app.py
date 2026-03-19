import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from utils.text_processor   import clean_text, get_text_stats, get_keywords
from utils.sentiment_engine import (analyze_overall, analyze_sentences,
                                    subjectivity_analysis, intensity_analysis,
                                    sarcasm_detection)
from utils.emotion_detector import detect_emotions, EMOTION_COLORS, EMOTION_ICONS
from utils.aspect_analyzer  import aspect_based_sentiment
from data.sample_texts      import SAMPLE_TEXTS


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentimentAI Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 SentimentAI")
    st.caption("Deep Analysis Dashboard")
    st.divider()

    mode = st.radio("Analysis Mode", ["Single Text", "Batch Analysis"])
    st.divider()

    st.subheader("⚡ Quick Samples")
    for name in SAMPLE_TEXTS:
        if st.button(name, use_container_width=True):
            st.session_state["sample_text"] = SAMPLE_TEXTS[name]

    st.divider()



# ── Main ──────────────────────────────────────────────────────────────────────
st.title("🧠 SentimentAI — Deep Analysis Dashboard")
st.caption("Powered by VADER · TextBlob · NLTK · Plotly")
st.divider()


# ══════════════════════════════════════════════════════════════════════════════
#  MODE 1 — SINGLE TEXT
# ══════════════════════════════════════════════════════════════════════════════
if mode == "Single Text":
    default_text = st.session_state.get("sample_text", "")

    text_input = st.text_area(
        "Enter your text below",
        value=default_text,
        height=150,
        placeholder="Type or paste any text — review, tweet, article, feedback...",
        help="Max 10,000 characters. Press Ctrl+Enter or click Analyze.",
    )

    col_btn, col_clear, col_count = st.columns([1, 1, 4])
    with col_btn:
        analyze_clicked = st.button("⚡ Analyze", type="primary", use_container_width=True)
    with col_clear:
        if st.button("🗑 Clear", use_container_width=True):
            st.session_state["sample_text"] = ""
            st.rerun()
    with col_count:
        st.caption(f"Characters: {len(text_input)} / 10,000")

    if analyze_clicked:
        if not text_input.strip():
            st.warning("Please enter some text to analyze.")
            st.stop()
        if len(text_input) > 10000:
            st.error("Text too long! Max 10,000 characters.")
            st.stop()

        cleaned = clean_text(text_input)

        with st.spinner("Analyzing sentiment patterns..."):

            overall    = analyze_overall(cleaned)
            sentences  = analyze_sentences(cleaned)
            emotions   = detect_emotions(cleaned)
            aspects    = aspect_based_sentiment(cleaned)
            sub_obj    = subjectivity_analysis(cleaned)
            intensity  = intensity_analysis(cleaned)
            sarcasm = sarcasm_detection(str(text_input))
            stats      = get_text_stats(text_input)
            keywords   = get_keywords(cleaned)

        st.divider()

        # ── ROW 1 — Top KPI Metrics ──────────────────────────────────────────
        st.subheader("📊 Overall Sentiment")
        m1, m2, m3, m4, m5 = st.columns(5)

        sentiment_emoji = {
            "Very Positive": "🟢", "Positive": "🟩",
            "Neutral": "⬜", "Negative": "🟥", "Very Negative": "🔴"
        }

        m1.metric("Sentiment",    f"{sentiment_emoji.get(overall['label'],'')} {overall['label']}")
        m2.metric("VADER Score",  overall['compound'])
        m3.metric("TextBlob",     overall['textblob'])
        m4.metric("Confidence",   f"{overall['confidence']}%")
        m5.metric("Subjectivity", f"{sub_obj['subjectivity']}%")

        st.divider()

        # ── ROW 2 — VADER Breakdown + Text Stats ────────────────────────────
        col_a, col_b = st.columns([3, 2])

        with col_a:
            st.subheader("📈 VADER Sentiment Breakdown")
            fig_vader = go.Figure(go.Bar(
                x=["Positive", "Negative", "Neutral"],
                y=[overall['vader_pos'], overall['vader_neg'], overall['vader_neu']],
                marker_color=["#22c55e", "#ef4444", "#94a3b8"],
                text=[f"{v}%" for v in [overall['vader_pos'],overall['vader_neg'],overall['vader_neu']]],
                textposition='outside',
            ))
            fig_vader.update_layout(
                yaxis_title="Percentage (%)", xaxis_title="",
                plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                height=300, showlegend=False,
                yaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
            )
            st.plotly_chart(fig_vader, use_container_width=True)

        with col_b:
            st.subheader("📋 Text Statistics")
            for label, value in stats.items():
                st.metric(label, value)

        st.divider()

        # ── ROW 3 — Emotion Detection ────────────────────────────────────────
        st.subheader("🎭 Emotion Detection (8 Emotions)")

        if emotions:
            em_df = pd.DataFrame([
                {"Emotion": f"{EMOTION_ICONS.get(k,'')} {k}", "Score": v, "Color": EMOTION_COLORS.get(k,"#888")}
                for k, v in sorted(emotions.items(), key=lambda x: -x[1])
            ])
            fig_em = px.bar(
                em_df, x="Score", y="Emotion", orientation='h',
                color="Emotion",
                color_discrete_map={row["Emotion"]: row["Color"] for _, row in em_df.iterrows()},
                text="Score",
            )
            fig_em.update_traces(texttemplate='%{text}%', textposition='outside')
            fig_em.update_layout(
                plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                showlegend=False, height=350,
                xaxis=dict(title="Percentage (%)", gridcolor='rgba(255,255,255,0.1)'),
                yaxis_title="",
            )
            st.plotly_chart(fig_em, use_container_width=True)
        else:
            st.info("No strong emotions detected in this text.")

        st.divider()

        # ── ROW 4 — Sentence Flow Chart ──────────────────────────────────────
        st.subheader("📉 Sentiment Flow (Sentence by Sentence)")

        if len(sentences) > 1:
            flow_df = pd.DataFrame(sentences)
            flow_df["Sentence #"] = [f"S{i+1}" for i in range(len(flow_df))]

            fig_flow = go.Figure()
            fig_flow.add_trace(go.Scatter(
                x=flow_df["Sentence #"],
                y=flow_df["compound"],
                mode='lines+markers',
                line=dict(color='#7c6af7', width=2),
                marker=dict(
                    color=flow_df["color"], size=10,
                    line=dict(color='white', width=1)
                ),
                hovertemplate='<b>%{customdata}</b><br>Score: %{y}<extra></extra>',
                customdata=flow_df["sentence"].str[:60] + "...",
            ))
            fig_flow.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
            fig_flow.add_hrect(y0=0.2, y1=1,   fillcolor="rgba(34,197,94,0.05)", line_width=0)
            fig_flow.add_hrect(y0=-1,  y1=-0.2, fillcolor="rgba(239,68,68,0.05)", line_width=0)
            fig_flow.update_layout(
                plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(range=[-1.1, 1.1], title="Sentiment Score",
                           gridcolor='rgba(255,255,255,0.1)'),
                xaxis_title="Sentence",
                height=320,
            )
            st.plotly_chart(fig_flow, use_container_width=True)
        else:
            st.info("Add more sentences to see the sentiment flow chart.")

        st.divider()

        # ── ROW 5 — Subjectivity + Sarcasm + Intensity ───────────────────────
        st.subheader("🔬 Advanced Analysis")
        col_sub, col_sarc, col_int = st.columns(3)

        with col_sub:
            st.markdown("**Subjectivity vs Objectivity**")
            fig_sub = go.Figure(go.Pie(
                values=[sub_obj['subjectivity'], sub_obj['objectivity']],
                labels=['Subjective', 'Objective'],
                hole=0.6,
                marker_colors=['#f472b6', '#2dd4bf'],
            ))
            fig_sub.update_layout(
                height=220, showlegend=True,
                paper_bgcolor='rgba(0,0,0,0)',
                annotations=[dict(text=sub_obj['label'], x=0.5, y=0.5,
                                  font_size=11, showarrow=False)]
            )
            st.plotly_chart(fig_sub, use_container_width=True)

        with col_sarc:
            st.markdown("**Sarcasm / Irony Detection**")
            fig_sarc = go.Figure(go.Indicator(
                mode="gauge+number",
                value=sarcasm['score'],
                number={'suffix': '%'},
                gauge=dict(
                    axis=dict(range=[0, 100]),
                    bar=dict(color="#fbbf24"),
                    steps=[
                        dict(range=[0,  30], color='rgba(34,197,94,0.2)'),
                        dict(range=[30, 60], color='rgba(251,191,36,0.2)'),
                        dict(range=[60,100], color='rgba(239,68,68,0.2)'),
                    ],
                    threshold=dict(line=dict(color="red",width=2), value=60),
                ),
            ))
            fig_sarc.update_layout(height=220, paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_sarc, use_container_width=True)
            if sarcasm['signals']:
                for sig in sarcasm['signals']:
                    st.caption(f"⚠ {sig}")

        with col_int:
            st.markdown("**Language Intensity**")
            fig_int = go.Figure(go.Indicator(
                mode="gauge+number",
                value=intensity['score'],
                title={'text': intensity['level']},
                gauge=dict(
                    axis=dict(range=[0, 100]),
                    bar=dict(color="#7c6af7"),
                    steps=[
                        dict(range=[0,  40], color='rgba(148,163,184,0.2)'),
                        dict(range=[40, 70], color='rgba(124,106,247,0.2)'),
                        dict(range=[70,100], color='rgba(167,139,250,0.3)'),
                    ],
                ),
            ))
            fig_int.update_layout(height=220, paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_int, use_container_width=True)
            if intensity['intensifiers']:
                st.caption("🔥 Intensifiers: " + ", ".join(intensity['intensifiers']))
            if intensity['diminishers']:
                st.caption("❄️ Diminishers: " + ", ".join(intensity['diminishers']))

        st.divider()

        # ── ROW 6 — Keywords ─────────────────────────────────────────────────
        st.subheader("🔑 Top Keywords")
        if keywords:
            kw_df = pd.DataFrame(keywords)
            fig_kw = px.treemap(
                kw_df, path=['word'], values='count',
                color='count', color_continuous_scale='Purples',
            )
            fig_kw.update_layout(height=300, paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_kw, use_container_width=True)

        st.divider()

        # ── ROW 7 — Aspect-Based Sentiment ───────────────────────────────────
        st.subheader("🎯 Aspect-Based Sentiment Analysis")
        if aspects:
            asp_col1, asp_col2 = st.columns([2, 3])
            with asp_col1:
                for cat, info in aspects.items():
                    sentiment_bar_color = {"Very Positive":"🟢","Positive":"🟩",
                                           "Neutral":"⬜","Negative":"🟥","Very Negative":"🔴"}
                    icon = sentiment_bar_color.get(info['label'], '⬜')
                    st.metric(
                        label=f"{icon} {cat}",
                        value=info['label'],
                        delta=f"Score: {info['score']} | {info['mentions']} mention(s)"
                    )
            with asp_col2:
                asp_df = pd.DataFrame([
                    {"Aspect": cat, "Score": info['score'], "Color": info['color']}
                    for cat, info in aspects.items()
                ])
                fig_asp = px.bar(
                    asp_df, x="Aspect", y="Score",
                    color="Aspect",
                    color_discrete_map={row["Aspect"]: row["Color"] for _, row in asp_df.iterrows()},
                    text="Score",
                )
                fig_asp.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                    height=300, showlegend=False,
                    yaxis=dict(range=[-1, 1], gridcolor='rgba(255,255,255,0.1)'),
                )
                fig_asp.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.4)")
                st.plotly_chart(fig_asp, use_container_width=True)
        else:
            st.info("No specific product/service aspects detected in this text.")

        st.divider()

        # ── ROW 8 — Sentence Level Table ─────────────────────────────────────
        st.subheader("📝 Sentence-Level Breakdown")
        sent_df = pd.DataFrame(sentences)[['sentence','label','compound','positive','negative','neutral']]
        sent_df.columns = ['Sentence','Label','Compound','Positive','Negative','Neutral']
        sent_df.index   = sent_df.index + 1

        def color_label(val):
            colors = {"Very Positive":"background-color:#14532d;color:#86efac",
                      "Positive":"background-color:#166534;color:#bbf7d0",
                      "Neutral":"background-color:#1e293b;color:#94a3b8",
                      "Negative":"background-color:#7f1d1d;color:#fca5a5",
                      "Very Negative":"background-color:#450a0a;color:#f87171"}
            return colors.get(val, "")

        styled = sent_df.style.applymap(color_label, subset=['Label'])
        st.dataframe(styled, use_container_width=True, height=300)


# ══════════════════════════════════════════════════════════════════════════════
#  MODE 2 — BATCH ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.subheader("📦 Batch Analysis")
    st.caption("Enter multiple texts — one per line. Max 50 texts.")

    batch_input = st.text_area("Paste texts (one per line)", height=200)
    if st.button("📊 Run Batch Analysis", type="primary"):
        texts = [t.strip() for t in batch_input.strip().split('\n') if t.strip()]
        if not texts:
            st.warning("Enter at least one text.")
            st.stop()
        if len(texts) > 50:
            st.error("Max 50 texts allowed.")
            st.stop()

        with st.spinner(f"Analyzing {len(texts)} texts..."):
            results = []
            progress = st.progress(0)
            for i, text in enumerate(texts):
                cleaned  = clean_text(text)
                overall  = analyze_overall(cleaned)
                results.append({
                    "#":        i + 1,
                    "Text":     text[:80] + ("..." if len(text) > 80 else ""),
                    "Label":    overall['label'],
                    "Score":    overall['compound'],
                    "Positive": overall['vader_pos'],
                    "Negative": overall['vader_neg'],
                    "Neutral":  overall['vader_neu'],
                })
                progress.progress((i + 1) / len(texts))

        st.divider()

        df = pd.DataFrame(results)

        # Summary metrics
        from collections import Counter
        summary = Counter(r['Label'] for r in results)
        avg     = round(sum(r['Score'] for r in results) / len(results), 3)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Texts",    len(results))
        c2.metric("Avg Score",      avg)
        c3.metric("Very Positive",  summary.get("Very Positive", 0))
        c4.metric("Neutral",        summary.get("Neutral", 0))
        c5.metric("Negative",       summary.get("Negative", 0) + summary.get("Very Negative", 0))

        st.divider()

        col_pie, col_bar = st.columns(2)
        with col_pie:
            st.subheader("Distribution")
            pie_df = pd.DataFrame(list(summary.items()), columns=["Label","Count"])
            color_map = {"Very Positive":"#22c55e","Positive":"#86efac",
                         "Neutral":"#94a3b8","Negative":"#f87171","Very Negative":"#ef4444"}
            fig_pie = px.pie(pie_df, values="Count", names="Label",
                             color="Label", color_discrete_map=color_map, hole=0.4)
            fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=300)
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_bar:
            st.subheader("Score per Text")
            fig_b = px.bar(df, x="#", y="Score",
                           color="Label", color_discrete_map=color_map,
                           hover_data=["Text"])
            fig_b.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
            fig_b.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                                plot_bgcolor='rgba(0,0,0,0)', height=300)
            st.plotly_chart(fig_b, use_container_width=True)

        st.subheader("📋 Detailed Results")
        st.dataframe(df, use_container_width=True, height=400)

        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇ Download Results as CSV", csv,
                           "sentiment_results.csv", "text/csv")