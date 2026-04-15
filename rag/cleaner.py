import re

def clean_text(text):
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    # Fix broken words like "biometr ic"
    text = re.sub(r'(\w)\s+(\w)', r'\1\2', text)

    return text.strip()