from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)

EMOTION_KEYWORDS = {
    "Joy":          ["happy","joyful","excited","love","wonderful","amazing","great",
                     "fantastic","delighted","cheerful","ecstatic","thrilled","glad"],
    "Sadness":      ["sad","unhappy","depressed","miserable","heartbroken","sorrowful",
                     "grief","crying","tears","lonely","hopeless","disappointed"],
    "Anger":        ["angry","furious","rage","hate","irritated","annoyed","mad",
                     "outraged","frustrated","hostile","livid","infuriated"],
    "Fear":         ["afraid","scared","fearful","terrified","nervous","anxious",
                     "worried","panic","dread","horror","uneasy","threatened"],
    "Surprise":     ["surprised","shocked","astonished","amazed","stunned",
                     "unexpected","sudden","wow","unbelievable","incredible"],
    "Disgust":      ["disgusting","revolting","gross","nasty","horrible","awful",
                     "yuck","repulsive","nauseating","vile","appalling"],
    "Trust":        ["trust","reliable","honest","loyal","faithful","dependable",
                     "believe","confident","secure","assured","credible"],
    "Anticipation": ["hope","expect","await","eager","excited","anticipate",
                     "prepare","ready","soon","planning"],
}

EMOTION_COLORS = {
    "Joy":          "#fbbf24",
    "Sadness":      "#60a5fa",
    "Anger":        "#f87171",
    "Fear":         "#a78bfa",
    "Surprise":     "#2dd4bf",
    "Disgust":      "#f472b6",
    "Trust":        "#34d399",
    "Anticipation": "#fb923c",
}

EMOTION_ICONS = {
    "Joy":          "😊",
    "Sadness":      "😢",
    "Anger":        "😠",
    "Fear":         "😨",
    "Surprise":     "😮",
    "Disgust":      "🤢",
    "Trust":        "🤝",
    "Anticipation": "🔮",
}


def detect_emotions(text: str) -> dict:
    words  = word_tokenize(text.lower())
    scores = {}
    for emotion, keywords in EMOTION_KEYWORDS.items():
        count = sum(1 for w in words if w in keywords)
        if count > 0:
            scores[emotion] = count
    total = sum(scores.values()) or 1
    return {k: round(v / total * 100, 1) for k, v in scores.items()}