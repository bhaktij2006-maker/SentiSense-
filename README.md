#  SentiSense 

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3776AB?style=for-the-badge&logo=python&logoColor=white)
![VADER](https://img.shields.io/badge/VADER-412991?style=for-the-badge&logoColor=white)
![TextBlob](https://img.shields.io/badge/TextBlob-009688?style=for-the-badge&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

**A deep NLP-powered sentiment analysis dashboard that detects emotions, sarcasm, intensity, aspect-based sentiment, and sentence-level flow — with stunning interactive visualizations.**

</div>

---

##  Features

| Feature | Description |
|---------|-------------|
| 🎭 **8-Emotion Detection** | Detects Joy, Anger, Sadness, Fear, Surprise, Disgust, Trust, Anticipation |
| 📊 **Overall Sentiment** | VADER + TextBlob dual-engine analysis with confidence score |
| 📉 **Sentence Flow Chart** | Visualize how sentiment changes sentence by sentence |
| 🔍 **Subjectivity Analysis** | Measure how subjective vs objective the text is |
| ⚠️ **Sarcasm / Irony Detection** | Gauge-based sarcasm score with signal indicators |
| ⚡ **Language Intensity** | Detect intensifiers ("very", "extremely") and diminishers |
| 🎯 **Aspect-Based Analysis** | Sentiment broken down by specific topics/aspects |
| 🔑 **Top Keywords** | Treemap visualization of most frequent keywords |
| 📦 **Batch Analysis** | Analyze up to 50 texts at once with CSV export |
| 📝 **Sentence-Level Table** | Per-sentence breakdown with color-coded labels |

---

##  NLP Engines Used

| Library | Purpose |
|---------|---------|
| `VADER` | Fast rule-based sentiment scoring |
| `TextBlob` | Polarity & subjectivity analysis |
| `NLTK` | Text tokenization & preprocessing |
| `emoji` | Emoji handling in text |
| `WordCloud` | Keyword frequency visualization |

---

##  Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | Streamlit |
| **NLP** | VADER, TextBlob, NLTK |
| **Visualization** | Plotly, Matplotlib, WordCloud |
| **Data** | Pandas |
| **Text Processing** | emoji, NLTK |

---

##  Project Structure

```
SentiSense/
│
├── app.py                        # Main Streamlit dashboard
│
├── utils/
│   ├── text_processor.py         # Text cleaning, stats, keywords
│   ├── sentiment_engine.py       # VADER + TextBlob analysis
│   ├── emotion_detector.py       # 8-emotion detection logic
│   └── aspect_analyzer.py        # Aspect-based sentiment
│
├── data/
│   └── sample_texts.py           # Built-in sample texts for demo
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

##  Installation & Setup

### Prerequisites
- Python 3.10+

### 1️ Clone the Repository
```bash
git clone https://github.com/bhaktij2006-maker/SentiSense.git
cd SentiSense
```

### 2️ Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3️ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️ Download NLTK Data
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### 5️ Run the App
```bash
streamlit run app.py
```
App will open at: `http://localhost:8501`

---

##  Analysis Modes

###  Single Text Mode
Paste any text — review, tweet, article, feedback — and get:
- Overall sentiment label + score
- 8-emotion breakdown chart
- Sentence-by-sentence flow visualization
- Sarcasm & intensity gauges
- Aspect-based sentiment
- Top keywords treemap

###  Batch Mode
- Paste up to **50 texts** (one per line)
- Get distribution pie chart + score bar chart
- Download full results as **CSV**

---

##  Use Cases

- 📱 **Social Media Analysis** — Analyze tweets, comments, posts
- ⭐ **Product Reviews** — Understand customer feedback
- 📰 **News Sentiment** — Gauge tone of news articles
- 🏢 **Employee Feedback** — HR sentiment tracking
- 🎓 **Research & NLP Projects** — Academic use cases

---

##  Future Improvements

- [ ] Multi-language sentiment support
- [ ] Real-time Twitter/X feed analysis
- [ ] User login & history saving
- [ ] PDF report export
- [ ] Fine-tuned transformer model (BERT/RoBERTa)
- [ ] Deploy on Streamlit Cloud

---

##  Author

**Bhakti Jain**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-bhakti--jain--ai-0077B5?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/bhakti-jain-ai)
[![GitHub](https://img.shields.io/badge/GitHub-bhaktij2006--maker-181717?style=flat&logo=github)](https://github.com/bhaktij2006-maker)

