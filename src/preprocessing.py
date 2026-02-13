import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words('english'))

def load_data(path):
    # Skip first broken header row
    df = pd.read_csv(path, skiprows=1, header=None)

    # Remove outer quotes
    df = df[0].str.strip('"')

    # Split correctly using ", "
    df = df.str.split(', ', expand=True)

    # Rename columns manually
    df.columns = [
        'Text',
        'Sentiment',
        'Source',
        'Date/Time',
        'User ID',
        'Location',
        'Confidence Score'
    ]

    return df


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)


def preprocess_dataframe(df):
    df = df.dropna(subset=['Text'])
    df['clean_text'] = df['Text'].apply(clean_text)
    return df
