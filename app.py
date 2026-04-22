from pathlib import Path

import gradio as gr
import joblib
import matplotlib
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Web-Application-Deployment" / "model.h5"
TOKENIZER_PATH = BASE_DIR / "Web-Application-Deployment" / "tokenizer.pkl"
MAX_SEQUENCE_LENGTH = 200

model = load_model(MODEL_PATH)
tokenizer = joblib.load(TOKENIZER_PATH)


def get_level(score: float) -> str:
    if score <= 0.2:
        return "Bad"
    if score <= 0.4:
        return "Average"
    if score <= 0.6:
        return "Good"
    if score <= 0.8:
        return "Very Good"
    return "Outstanding"


def build_plot(score: float):
    figure, axis = plt.subplots(figsize=(5, 3))
    axis.bar(["Negative", "Positive"], [1 - score, score], color=["#d9534f", "#2e8b57"])
    axis.set_ylim(0, 1)
    axis.set_xlabel("Sentiment")
    axis.set_ylabel("Confidence")
    axis.set_title("Sentiment Confidence")
    figure.tight_layout()
    return figure


def predict_review(review: str):
    review = (review or "").strip()
    if not review:
        raise gr.Error("Please enter a movie review before running prediction.")

    sequence = tokenizer.texts_to_sequences([review])
    padded_sequence = pad_sequences(sequence, maxlen=MAX_SEQUENCE_LENGTH)
    prediction = float(model.predict(padded_sequence, verbose=0)[0][0])

    sentiment = "Positive" if prediction > 0.5 else "Negative"
    level = get_level(prediction)
    result = (
        f"Sentiment: {sentiment}\n"
        f"Level: {level}\n"
        f"Positive confidence: {prediction:.2%}"
    )

    return result, build_plot(prediction)


with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # IMDB Movie Review Sentiment Analysis
        Enter a movie review to predict whether the sentiment is positive or negative,
        along with a simple review level from Bad to Outstanding.
        """
    )

    review_input = gr.Textbox(
        label="Movie Review",
        lines=8,
        placeholder="Write an IMDB-style movie review here...",
    )
    analyze_button = gr.Button("Analyze Review", variant="primary")
    prediction_output = gr.Textbox(label="Prediction")
    confidence_plot = gr.Plot(label="Confidence Graph")

    gr.Examples(
        examples=[
            ["This movie was brilliantly acted, emotionally rich, and worth every minute."],
            ["The plot was boring, the pacing dragged, and I regret watching it."],
        ],
        inputs=review_input,
    )

    analyze_button.click(
        fn=predict_review,
        inputs=review_input,
        outputs=[prediction_output, confidence_plot],
    )
    review_input.submit(
        fn=predict_review,
        inputs=review_input,
        outputs=[prediction_output, confidence_plot],
    )


if __name__ == "__main__":
    demo.launch()
