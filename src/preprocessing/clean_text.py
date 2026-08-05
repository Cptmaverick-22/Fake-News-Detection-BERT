"""
BERT-compatible text preprocessing utilities.

This module performs only lightweight cleaning
required before transformer tokenization.

Applied:
- HTML tag removal
- URL removal
- whitespace normalization
- lowercase conversion

Not applied:
- Stopword removal
- Stemming
- Lemmatization
- Punctuation removal
- Number removal
"""


import re
from bs4 import BeautifulSoup



def clean_text(text):
    """
    Clean news article text.

    Parameters
    ----------
    text : str
        Raw news text

    Returns
    -------
    str
        Cleaned text
    """

    # Handle missing/non-string values
    if not isinstance(text, str):
        return ""


    # Remove HTML content
    text = BeautifulSoup(
        text,
        "html.parser"
    ).get_text()


    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )


    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    )


    # Lowercase text
    text = text.lower()


    return text.strip()