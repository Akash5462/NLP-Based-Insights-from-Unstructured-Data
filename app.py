import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from transformers import pipeline
import spacy
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

st.set_page_config(page_title="NLP Insights Dashboard", layout="wide")
st.title("NLP-Based Insights from Unstructured Data")

uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.write(df.head())
    st.write("Columns:", df.columns)

    # Detect text column
    possible_text_cols = ['Text', 'text', 'review', 'Review', 'reviewText', 'content']
    text_column = None

    for col in possible_text_cols:
        if col in df.columns:
            text_column = col
            break

    if text_column is None:
        st.error("No valid text column found.")
        st.stop()

    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z]', ' ', text)
        tokens = word_tokenize(text)
        tokens = [word for word in tokens if word not in stop_words]
        return " ".join(tokens)

    df = df.dropna(subset=[text_column])
    df["clean_text"] = df[text_column].apply(clean_text)

    st.header("⬇ Download Processed Data")
    st.download_button(
        label="Download Cleaned Dataset",
        data=df.to_csv(index=False).encode('utf-8'),
        file_name='processed_data.csv',
        mime='text/csv'
    )

    st.header("Transformer-Based Sentiment Analysis")

    sentiment_pipeline = pipeline("sentiment-analysis")

    sample_texts = df["clean_text"].head(100).tolist()
    results = sentiment_pipeline(sample_texts)

    sentiments = [res['label'] for res in results]
    df_sample = df.head(100).copy()
    df_sample["Predicted_Sentiment"] = sentiments

    sentiment_counts = df_sample["Predicted_Sentiment"].value_counts()

    fig1, ax1 = plt.subplots()
    sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, ax=ax1)
    plt.title("Sentiment Distribution (Sample 100)")
    st.pyplot(fig1)

    st.download_button(
        label="Download Sentiment Results",
        data=df_sample.to_csv(index=False).encode('utf-8'),
        file_name="sentiment_results.csv",
        mime="text/csv"
    )

    st.header("WordCloud")

    text_data = " ".join(df["clean_text"].tolist())
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text_data)

    fig2, ax2 = plt.subplots(figsize=(10,5))
    ax2.imshow(wordcloud, interpolation="bilinear")
    ax2.axis("off")
    st.pyplot(fig2)

    wordcloud.to_file("wordcloud.png")

    with open("wordcloud.png", "rb") as file:
        st.download_button(
            label="Download WordCloud Image",
            data=file,
            file_name="wordcloud.png",
            mime="image/png"
        )

    st.header("Topic Modeling (LDA)")

    vectorizer = CountVectorizer(max_df=0.9, min_df=5, stop_words='english')
    X = vectorizer.fit_transform(df["clean_text"])

    lda = LatentDirichletAllocation(n_components=5, random_state=42)
    lda.fit(X)

    words = vectorizer.get_feature_names_out()
    topics_text = ""

    for idx, topic in enumerate(lda.components_):
        top_words = [words[i] for i in topic.argsort()[-10:]]
        topic_line = f"Topic {idx+1}: {', '.join(top_words)}"
        st.write(topic_line)
        topics_text += topic_line + "\n"

    st.download_button(
        label="Download Topics",
        data=topics_text,
        file_name="topics.txt",
        mime="text/plain"
    )

    st.header("Named Entity Recognition")

    nlp = spacy.load("en_core_web_sm")
    sample_doc = nlp(df[text_column].iloc[0])

    for ent in sample_doc.ents:
        st.write(f"{ent.text} → {ent.label_}")

    st.header("Business Insights")

    positive_count = sentiment_counts.get("POSITIVE", 0)
    negative_count = sentiment_counts.get("NEGATIVE", 0)

    if positive_count > negative_count:
        insight = "Overall sentiment is mostly positive. Customers are satisfied."
    else:
        insight = "Overall sentiment shows significant negative feedback. Improvement needed."

    st.success(insight)

    def generate_pdf_report():
        doc = SimpleDocTemplate("NLP_Report.pdf")
        elements = []
        styles = getSampleStyleSheet()

        elements.append(Paragraph("NLP Analysis Report", styles["Title"]))
        elements.append(Spacer(1, 0.5 * inch))
        elements.append(Paragraph(f"Positive Reviews: {positive_count}", styles["Normal"]))
        elements.append(Paragraph(f"Negative Reviews: {negative_count}", styles["Normal"]))
        elements.append(Spacer(1, 0.5 * inch))
        elements.append(Paragraph("Key Insight:", styles["Heading2"]))
        elements.append(Paragraph(insight, styles["Normal"]))

        doc.build(elements)

    generate_pdf_report()

    with open("NLP_Report.pdf", "rb") as pdf_file:
        st.download_button(
            label="Download Full PDF Report",
            data=pdf_file,
            file_name="NLP_Report.pdf",
            mime="application/pdf"
        )

else:
    st.info("Please upload a CSV dataset to begin.")
