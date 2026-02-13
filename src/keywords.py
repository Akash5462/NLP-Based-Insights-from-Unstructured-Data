from sklearn.feature_extraction.text import TfidfVectorizer

def extract_keywords(texts, top_n=20):
    vectorizer = TfidfVectorizer(max_features=1000)
    X = vectorizer.fit_transform(texts)

    scores = X.sum(axis=0)
    words = vectorizer.get_feature_names_out()

    word_scores = [(words[i], scores[0, i]) for i in range(len(words))]
    sorted_words = sorted(word_scores, key=lambda x: x[1], reverse=True)

    return sorted_words[:top_n]
