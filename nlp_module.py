import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from textblob import TextBlob
import re

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')

def extract_tasks(text):
    """Extract tasks from the text using NLP techniques"""
    # Tokenize sentences
    sentences = sent_tokenize(text)
    
    # Keywords that might indicate tasks
    task_keywords = ['completed', 'worked on', 'developed', 'created', 'implemented', 
                    'designed', 'built', 'fixed', 'resolved', 'analyzed', 'reviewed',
                    'tested', 'deployed', 'maintained', 'updated', 'improved']
    
    tasks = []
    for sentence in sentences:
        # Check if sentence contains task keywords
        if any(keyword in sentence.lower() for keyword in task_keywords):
            # Clean and format the task
            task = sentence.strip()
            if task not in tasks:
                tasks.append(task)
    
    return tasks

def summarize_report(text):
    """Generate a summary of the report using NLP"""
    # Tokenize sentences
    sentences = sent_tokenize(text)
    
    # If text is too short, return as is
    if len(sentences) <= 2:
        return text
    
    # Score sentences based on word frequency
    word_freq = {}
    for sentence in sentences:
        words = word_tokenize(sentence.lower())
        for word in words:
            if word not in stopwords.words('english'):
                word_freq[word] = word_freq.get(word, 0) + 1
    
    # Calculate sentence scores
    sentence_scores = {}
    for sentence in sentences:
        words = word_tokenize(sentence.lower())
        score = sum(word_freq.get(word, 0) for word in words if word not in stopwords.words('english'))
        sentence_scores[sentence] = score
    
    # Get top sentences
    summary_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    summary = ' '.join(sentence[0] for sentence in sorted(summary_sentences, key=lambda x: sentences.index(x[0])))
    
    return summary

def detect_sentiment(text):
    """Analyze the sentiment of the text"""
    # Create TextBlob object
    blob = TextBlob(text)
    
    # Get sentiment polarity (-1 to 1)
    sentiment = blob.sentiment.polarity
    
    # Normalize to 0-1 range
    normalized_sentiment = (sentiment + 1) / 2
    
    return normalized_sentiment

def get_productivity_score(sentiment, num_tasks):
    """Calculate productivity score based on sentiment and number of tasks"""
    # Base score from sentiment (0-50 points)
    sentiment_score = sentiment * 50
    
    # Task score (0-50 points)
    task_score = min(num_tasks * 10, 50)
    
    # Total score
    total_score = sentiment_score + task_score
    
    return total_score 