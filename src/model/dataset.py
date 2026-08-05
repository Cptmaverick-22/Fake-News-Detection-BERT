"""
PyTorch Dataset class for Fake News Detection.

Converts news articles into BERT-compatible inputs.
"""


import torch

from torch.utils.data import Dataset


from preprocessing.clean_text import clean_text

from tokenizer.bert_tokenizer import tokenize_text



class FakeNewsDataset(Dataset):
    """
    Custom PyTorch Dataset for BERT classification.
    """


    def __init__(
        self,
        dataframe,
        tokenizer
    ):
        """
        Parameters
        ----------
        dataframe:
            Pandas dataframe containing:

            title
            text
            subject
            label


        tokenizer:
            BERT tokenizer
        """

        self.data = dataframe.reset_index(
            drop=True
        )

        self.tokenizer = tokenizer



    def __len__(self):
        """
        Returns dataset size.
        """

        return len(self.data)



    def __getitem__(
        self,
        index
    ):
        """
        Returns one training sample.
        """


        row = self.data.iloc[index]


        # Combine title, article and subject
        text = (
            "Title: "
            + str(row["title"])
            +
            "\n\nArticle: "
            + str(row["text"])
            +
            "\n\nSubject: "
            + str(row["subject"])
        )


        # BERT-compatible cleaning
        text = clean_text(
            text
        )


        # Tokenization
        encoding = tokenize_text(
            text,
            self.tokenizer
        )


        return {

            "input_ids":
                encoding["input_ids"],


            "attention_mask":
                encoding["attention_mask"],


            "label":
                torch.tensor(
                    row["label"],
                    dtype=torch.long
                )
        }