from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def calculate_metrics(
    labels,
    predictions
):

    accuracy = accuracy_score(
        labels,
        predictions
    )


    precision = precision_score(
        labels,
        predictions
    )


    recall = recall_score(
        labels,
        predictions
    )


    f1 = f1_score(
        labels,
        predictions
    )


    cm = confusion_matrix(
        labels,
        predictions
    )


    report = classification_report(
        labels,
        predictions
    )


    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }