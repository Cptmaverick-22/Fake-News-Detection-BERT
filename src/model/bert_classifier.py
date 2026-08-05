"""
BERT-based Fake News Classification Model.

Architecture:

BERT Encoder
      |
CLS Token Representation
      |
Dropout
      |
Linear Classification Layer
      |
Fake / Real
"""


import torch
import torch.nn as nn

from transformers import BertModel



class BertClassifier(nn.Module):
    """
    Custom BERT classifier for binary classification.
    """


    def __init__(
        self,
        model_name="bert-base-uncased",
        num_classes=2,
        dropout=0.3
    ):
        """
        Parameters
        ----------
        model_name:
            HuggingFace BERT model name

        num_classes:
            Number of output classes

        dropout:
            Dropout probability
        """

        super(BertClassifier, self).__init__()


        # Load pretrained BERT encoder
        self.bert = BertModel.from_pretrained(
            model_name
        )


        # BERT hidden size
        hidden_size = (
            self.bert.config.hidden_size
        )


        # Dropout layer
        self.dropout = nn.Dropout(
            dropout
        )


        # Classification head
        self.classifier = nn.Linear(
            hidden_size,
            num_classes
        )



    def forward(
        self,
        input_ids,
        attention_mask
    ):
        """
        Forward pass.

        Parameters
        ----------
        input_ids:
            Token IDs

        attention_mask:
            Padding mask


        Returns
        -------
        logits:
            Raw class scores
        """


        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )


        # CLS token representation
        cls_output = outputs.last_hidden_state[:, 0, :]


        cls_output = self.dropout(
            cls_output
        )


        logits = self.classifier(
            cls_output
        )


        return logits