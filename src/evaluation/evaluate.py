import torch
from tqdm import tqdm

from evaluation.metrics import calculate_metrics


def evaluate_model(
    model,
    data_loader,
    device
):

    model.eval()


    predictions = []
    actual_labels = []


    with torch.no_grad():

        for batch in tqdm(
            data_loader,
            desc="Evaluating"
        ):


            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            labels = batch["label"].to(device)


            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )


            preds = torch.argmax(
                outputs,
                dim=1
            )


            predictions.extend(
                preds.cpu().numpy()
            )


            actual_labels.extend(
                labels.cpu().numpy()
            )


    results = calculate_metrics(
        actual_labels,
        predictions
    )


    return results