import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq = pd.read_csv('faq.csv')
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(faq['Question'])

print('=== FAQ Chatbot ===')
while True:
    query = input('You: ')
    if query.lower() == 'exit':
        break

    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, X)
    idx = scores.argmax()
    print('Bot:', faq.iloc[idx]['Answer'])
