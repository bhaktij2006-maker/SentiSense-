from nltk.tokenize import sent_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from utils.sentiment_engine import get_sentiment_label

vader = SentimentIntensityAnalyzer()

ASPECT_CATEGORIES = {
    "Product":    ["product","item","quality","design","build","material",
                   "color","size","feature","performance","durability"],
    "Service":    ["service","support","staff","team","help","customer",
                   "response","assistant","representative","employee"],
    "Delivery":   ["delivery","shipping","package","arrived","fast","slow",
                   "late","dispatch","courier","tracking","damaged"],
    "Price":      ["price","cost","expensive","cheap","affordable","value",
                   "worth","money","budget","overpriced","discount"],
    "Experience": ["experience","overall","visit","feel","atmosphere",
                   "ambience","enjoyed","recommend","satisfied","disappointed"],
}


def aspect_based_sentiment(text: str) -> dict:
    sentences = sent_tokenize(text)
    aspects   = {}

    for sentence in sentences:
        sent_lower   = sentence.lower()
        vader_scores = vader.polarity_scores(sentence)

        for category, keywords in ASPECT_CATEGORIES.items():
            if any(k in sent_lower for k in keywords):
                aspects.setdefault(category, []).append({
                    "sentence": sentence,
                    "score":    vader_scores['compound'],
                    "label":    get_sentiment_label(vader_scores['compound'])[0],
                })

    result = {}
    for cat, data in aspects.items():
        avg          = sum(d['score'] for d in data) / len(data)
        label, color = get_sentiment_label(avg)
        result[cat]  = {
            "score":     round(avg, 3),
            "label":     label,
            "color":     color,
            "mentions":  len(data),
            "sentences": [d['sentence'] for d in data[:2]],
        }
    return result