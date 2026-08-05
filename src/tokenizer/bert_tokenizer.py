"""
BERT tokenizer module.

Responsible for converting cleaned news text
into BERT-compatible tensors.
"""


from transformers import BertTokenizer



MODEL_NAME = "bert-base-uncased"


MAX_LENGTH = 256



def load_tokenizer():
    """
    Load pretrained BERT tokenizer.
    """

    tokenizer = BertTokenizer.from_pretrained(
        MODEL_NAME
    )

    return tokenizer



def tokenize_text(
    text,
    tokenizer
):
    """
    Tokenize a single news article.

    Returns:
        input_ids
        attention_mask
    """

    encoding = tokenizer(
        text,
        add_special_tokens=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt"
    )


    return {
        "input_ids":
            encoding["input_ids"].squeeze(0),

        "attention_mask":
            encoding["attention_mask"].squeeze(0)
    }