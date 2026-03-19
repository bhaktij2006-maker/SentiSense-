from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize

vader = SentimentIntensityAnalyzer()


def get_sentiment_label(score: float):
    if score >=  0.6: return "Very Positive", "#22c55e"
    if score >=  0.2: return "Positive",      "#86efac"
    if score >= -0.2: return "Neutral",        "#94a3b8"
    if score >= -0.6: return "Negative",       "#f87171"
    return                   "Very Negative",  "#ef4444"


def analyze_overall(text: str) -> dict:
    blob         = TextBlob(text)
    vader_scores = vader.polarity_scores(text)
    compound     = vader_scores['compound']
    label, color = get_sentiment_label(compound)
    return {
        "label":        label,
        "color":        color,
        "compound":     round(compound, 3),
        "textblob":     round(blob.sentiment.polarity, 3),
        "subjectivity": round(blob.sentiment.subjectivity, 3),
        "confidence":   round(abs(compound) * 100, 1),
        "vader_pos":    round(vader_scores['pos'] * 100, 1),
        "vader_neg":    round(vader_scores['neg'] * 100, 1),
        "vader_neu":    round(vader_scores['neu'] * 100, 1),
    }


def analyze_sentences(text: str) -> list:
    results = []
    for s in sent_tokenize(text):
        v            = vader.polarity_scores(s)
        label, color = get_sentiment_label(v['compound'])
        results.append({
            "sentence": s,
            "compound": round(v['compound'], 3),
            "positive": round(v['pos'],      3),
            "negative": round(v['neg'],      3),
            "neutral":  round(v['neu'],      3),
            "label":    label,
            "color":    color,
        })
    return results


def subjectivity_analysis(text: str) -> dict:
    blob = TextBlob(text)
    sub  = round(blob.sentiment.subjectivity * 100, 1)
    obj  = round(100 - sub, 1)
    if sub > 70:   lbl = "Highly Subjective"
    elif sub > 40: lbl = "Subjective"
    elif sub > 20: lbl = "Balanced"
    else:          lbl = "Objective"
    return {"subjectivity": sub, "objectivity": obj, "label": lbl}


def intensity_analysis(text: str) -> dict:
    intensifiers = ['very','extremely','absolutely','completely','totally',
                    'incredibly','highly','deeply','strongly','really','utterly']
    diminishers  = ['slightly','somewhat','barely','hardly','little',
                    'fairly','rather','quite','mildly','partially']
    words     = text.lower().split()
    found_int = [w for w in words if w in intensifiers]
    found_dim = [w for w in words if w in diminishers]
    score     = max(0, min(100, 50 + len(found_int)*10 - len(found_dim)*5))
    if score > 75:   level = "Very High"
    elif score > 60: level = "High"
    elif score > 40: level = "Medium"
    else:            level = "Low"
    return {"score": score, "level": level,
            "intensifiers": found_int, "diminishers": found_dim}


def sarcasm_detection(text: str) -> dict:
    sarcastic_phrases = ['yeah right','sure','totally','oh great',
                         'just great','wonderful...','how nice','oh wow']
    exclamations = text.count('!')
    caps_ratio   = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    score, signals = 0, []
    if any(p in text.lower() for p in sarcastic_phrases):
        score += 40
        signals.append("Sarcastic phrase detected")
    if exclamations > 2:
        score += 20
        signals.append(f"{exclamations} exclamation marks")
    if caps_ratio > 0.3:
        score += 20
        signals.append(f"High CAPS ratio ({round(caps_ratio*100)}%)")
    blob = TextBlob(text)
    if blob.sentiment.polarity > 0.3 and any(p in text.lower() for p in sarcastic_phrases):
        score += 20
        signals.append("Positive words in negative context")
    return {"score": min(score, 100), "signals": signals}