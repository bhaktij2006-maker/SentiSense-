import re
import emoji
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from collections import Counter

nltk.download('punkt',            quiet=True)
nltk.download('stopwords',        quiet=True)
nltk.download('punkt_tab',        quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)


def clean_text(text: str) -> str:
    text = emoji.replace_emoji(text, replace='')
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^\w\s\.\!\?]', '', text)
    return text.strip()


def get_text_stats(text: str) -> dict:
    sentences = sent_tokenize(text)
    words     = text.split()
    return {
        "Characters":          len(text),
        "Words":               len(words),
        "Sentences":           len(sentences),
        "Avg Word Length":     round(sum(len(w) for w in words) / max(len(words), 1), 1),
        "Avg Sentence Length": round(len(words) / max(len(sentences), 1), 1),
    }


def get_keywords(text: str, top_n: int = 15) -> list:
    stop_words = set(stopwords.words('english'))
    words      = word_tokenize(text.lower())
    filtered   = [w for w in words if w.isalpha() and w not in stop_words and len(w) > 2]
    freq       = Counter(filtered)
    return [{"word": w, "count": c} for w, c in freq.most_common(top_n)]


def get_sentences(text: str) -> list:
    return sent_tokenize(text)