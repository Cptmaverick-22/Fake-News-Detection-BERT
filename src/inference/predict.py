import torch
import torch.nn.functional as F

from huggingface_hub import hf_hub_download

from model.bert_classifier import BertClassifier
from tokenizer.bert_tokenizer import load_tokenizer

from training.config import (
    DEVICE,
    MODEL_DIR
)


class FakeNewsPredictor:


    def __init__(self):

        self.device = DEVICE


        self.tokenizer = load_tokenizer()


        self.model = BertClassifier(
            num_classes=2
        )


        model_path = hf_hub_download(
        repo_id="Cptmaverick-22/fake-news-detection-bert",
        filename="best_model.pt"
        )

        self.model.load_state_dict(
        torch.load(
        model_path,
        map_location=self.device
        )
        )


        self.model.to(
            self.device
        )


        self.model.eval()



    def predict(
        self,
        text
    ):


        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=256,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt"
        )


        input_ids = encoding["input_ids"].to(
            self.device
        )

        attention_mask = encoding["attention_mask"].to(
            self.device
        )


        with torch.no_grad():

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )


            probabilities = F.softmax(
                outputs,
                dim=1
            )


            prediction = torch.argmax(
                probabilities,
                dim=1
            ).item()


            confidence = (
                probabilities[0][prediction]
                .item()
                *
                100
            )


        label = (
            "Fake News"
            if prediction == 0
            else
            "Real News"
        )


        return {
            "prediction": label,
            "confidence": confidence
        }