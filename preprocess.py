import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

def download_nltk_resources():
    """Ensure NLTK stopwords and tokenizers are downloaded."""
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
        # NLTK occasionally requires punkt_tab in newer versions, download it as well
        try:
            nltk.download('punkt_tab', quiet=True)
        except Exception:
            pass

# Pre-download resources when module is imported
download_nltk_resources()

ps = PorterStemmer()

def clean_text(text):
    """
    Cleans the input text by:
    1. Converting to lowercase
    2. Tokenizing
    3. Removing special characters & punctuation
    4. Removing stopwords
    5. Applying Porter Stemming
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Tokenize
    try:
        tokens = nltk.word_tokenize(text)
    except Exception:
        # Fallback to simple split if word_tokenize has issues
        tokens = text.split()
        
    # Get stopwords
    try:
        stop_words = set(stopwords.words('english'))
    except Exception:
        stop_words = set()
        
    cleaned_tokens = []
    
    for token in tokens:
        # Remove punctuation (keep alphanumeric tokens)
        # Strip any leading/trailing punctuation if split fallback was used
        token = token.strip(string.punctuation)
        if token.isalnum() and token not in stop_words:
            # Apply stemming
            cleaned_tokens.append(ps.stem(token))
            
    return " ".join(cleaned_tokens)
