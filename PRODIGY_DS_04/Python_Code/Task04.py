import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import re
import nltk
from wordcloud import WordCloud
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer
import warnings

warnings.filterwarnings('ignore')

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt')
nltk.download('vader_lexicon')

sns.set_style("whitegrid")

df = pd.read_csv(
    "/content/twitter_training.csv",
    names=["Tweet_ID","Entity","Sentiment","Tweet_Content"]
)

print("="*60)
print("DATASET OVERVIEW")
print("="*60)
print("Shape:",df.shape)
print("\nMissing Values")
print(df.isnull().sum())
print("\nDuplicates:",df.duplicated().sum())
print("\nSentiment Distribution")
print(df['Sentiment'].value_counts())

df.dropna(subset=['Tweet_Content'], inplace=True)
df.drop_duplicates(inplace=True)

def clean_text(text):
    text=str(text).lower()
    text=re.sub(r"http\\S+|www\\S+|https\\S+","",text)
    text=re.sub(r'@\\w+','',text)
    text=re.sub(r'#','',text)
    text=re.sub(r'[^a-zA-Z\\s]','',text)
    tokens=nltk.word_tokenize(text)
    stop_words=set(stopwords.words('english'))
    tokens=[w for w in tokens if w not in stop_words]
    lemmatizer=WordNetLemmatizer()
    tokens=[lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

df['Cleaned_Content']=df['Tweet_Content'].apply(clean_text)

def textblob_sentiment(text):
    polarity=TextBlob(text).sentiment.polarity
    if polarity>0:
        return 'Positive'
    elif polarity<0:
        return 'Negative'
    else:
        return 'Neutral'

df['TextBlob_Sentiment']=df['Cleaned_Content'].apply(textblob_sentiment)

sia=SentimentIntensityAnalyzer()

def vader_sentiment(text):
    score=sia.polarity_scores(text)['compound']
    if score>=0.05:
        return 'Positive'
    elif score<=-0.05:
        return 'Negative'
    else:
        return 'Neutral'

df['VADER_Sentiment']=df['Cleaned_Content'].apply(vader_sentiment)

df['Tweet_Length']=df['Cleaned_Content'].apply(len)

plt.figure(figsize=(10,6))
sns.countplot(data=df,x='TextBlob_Sentiment',palette='viridis')
plt.title("TextBlob Sentiment Distribution")
plt.show()

plt.figure(figsize=(10,6))
sns.countplot(data=df,x='VADER_Sentiment',palette='Set2')
plt.title("VADER Sentiment Distribution")
plt.show()

comparison=pd.crosstab(
    df['TextBlob_Sentiment'],
    df['VADER_Sentiment']
)

plt.figure(figsize=(8,6))
sns.heatmap(
    comparison,
    annot=True,
    cmap='Blues',
    fmt='d'
)
plt.title("TextBlob vs VADER")
plt.show()

plt.figure(figsize=(12,6))
df['Entity'].value_counts().head(10).plot(
    kind='barh',
    color='skyblue'
)
plt.title("Top 10 Entities")
plt.gca().invert_yaxis()
plt.show()

def get_top_ngrams(corpus,n=None,g=1):
    vec=CountVectorizer(
        ngram_range=(g,g)
    ).fit(corpus)

    bag=vec.transform(corpus)

    sum_words=bag.sum(axis=0)

    words_freq=[
        (word,sum_words[0,idx])
        for word,idx in vec.vocabulary_.items()
    ]

    words_freq=sorted(
        words_freq,
        key=lambda x:x[1],
        reverse=True
    )

    return words_freq[:n]

unigrams=get_top_ngrams(
    df['Cleaned_Content'],
    20,
    1
)

bigrams=get_top_ngrams(
    df['Cleaned_Content'],
    20,
    2
)

trigrams=get_top_ngrams(
    df['Cleaned_Content'],
    20,
    3
)

unigram_df=pd.DataFrame(
    unigrams,
    columns=['Word','Count']
)

bigram_df=pd.DataFrame(
    bigrams,
    columns=['Bigram','Count']
)

trigram_df=pd.DataFrame(
    trigrams,
    columns=['Trigram','Count']
)

plt.figure(figsize=(12,6))
sns.barplot(
    data=unigram_df,
    x='Count',
    y='Word',
    palette='magma'
)
plt.title("Top 20 Words")
plt.show()

plt.figure(figsize=(12,8))
sns.barplot(
    data=bigram_df,
    x='Count',
    y='Bigram',
    palette='rocket'
)
plt.title("Top 20 Bigrams")
plt.show()

plt.figure(figsize=(12,8))
sns.barplot(
    data=trigram_df,
    x='Count',
    y='Trigram',
    palette='crest'
)
plt.title("Top 20 Trigrams")
plt.show()

positive_text=" ".join(
    df[
        df['TextBlob_Sentiment']=="Positive"
    ]['Cleaned_Content']
)

negative_text=" ".join(
    df[
        df['TextBlob_Sentiment']=="Negative"
    ]['Cleaned_Content']
)

wc_pos=WordCloud(
    width=1000,
    height=500,
    background_color='white',
    colormap='Greens'
).generate(positive_text)

wc_neg=WordCloud(
    width=1000,
    height=500,
    background_color='white',
    colormap='Reds'
).generate(negative_text)

plt.figure(figsize=(18,8))

plt.subplot(1,2,1)
plt.imshow(wc_pos)
plt.axis("off")
plt.title("Positive Word Cloud")

plt.subplot(1,2,2)
plt.imshow(wc_neg)
plt.axis("off")
plt.title("Negative Word Cloud")

plt.show()

entity_sentiment=pd.crosstab(
    df['Entity'],
    df['TextBlob_Sentiment']
)

top_entities=df['Entity'].value_counts().head(10).index

entity_sentiment=entity_sentiment.loc[top_entities]

entity_sentiment.plot(
    kind='bar',
    stacked=True,
    figsize=(14,7)
)

plt.title(
    "Top 10 Entities vs Sentiment"
)

plt.ylabel("Tweet Count")
plt.show()

plt.figure(figsize=(10,6))

sns.boxplot(
    data=df,
    x='TextBlob_Sentiment',
    y='Tweet_Length'
)

plt.title(
    "Tweet Length by Sentiment"
)

plt.show()

fig = px.pie(
    df,
    names='TextBlob_Sentiment',
    hole=0.5,
    title='Overall Sentiment Distribution'
)

fig.show()

print("\n"+"="*60)
print("KPI DASHBOARD")
print("="*60)

print(
    "Total Tweets:",
    len(df)
)

print(
    "Positive %",
    round(
        (df['TextBlob_Sentiment']=="Positive").mean()*100,
        2
    )
)

print(
    "Negative %",
    round(
        (df['TextBlob_Sentiment']=="Negative").mean()*100,
        2
    )
)

print(
    "Neutral %",
    round(
        (df['TextBlob_Sentiment']=="Neutral").mean()*100,
        2
    )
)

print(
    "Top Entity:",
    df['Entity'].mode()[0]
)

print(
    "Average Tweet Length:",
    round(
        df['Tweet_Length'].mean(),
        2
    )
)

print("\n"+"="*60)
print("BUSINESS INSIGHTS")
print("="*60)

print("1. Social media sentiment shows overall public opinion.")
print("2. Negative tweets indicate customer pain points.")
print("3. Positive tweets indicate satisfaction drivers.")
print("4. Entity-level analysis reveals brand reputation.")
print("5. Word clouds highlight frequently discussed topics.")
print("6. N-gram analysis identifies trending phrases.")
print("7. Tweet length varies across sentiment classes.")
print("8. VADER performs better on social media language.")
print("9. Sentiment monitoring can support marketing decisions.")
print("10. Brands can use these insights to improve customer engagement.")