---
title: IMDB Movie Review Sentiment Analysis
emoji: "🎬"
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.9.0
app_file: app.py
pinned: false
---

# IMDB Movie Review Sentiment Analysis

This project predicts the sentiment of IMDB-style movie reviews as `Positive` or `Negative` and maps the prediction score into a review level: `Bad`, `Average`, `Good`, `Very Good`, or `Outstanding`.

The repository is now ready to be used directly as a Hugging Face Space from the repository root.

## Repository structure

- `app.py`: Root Gradio app for Hugging Face Spaces and local runs.
- `requirements.txt`: Dependencies for deployment.
- `Model-Testing/`: Notebook, dataset, trained model, and tokenizer used during experimentation.
- `Web-Application-Deployment/`: Original deployment folder that stores the trained `model.h5` and `tokenizer.pkl`.

## Features

- Predicts whether a review is positive or negative.
- Assigns a quality level from `Bad` to `Outstanding`.
- Displays a confidence graph for the prediction.
- Works locally and is ready to import into Hugging Face Spaces.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

## Deploy on Hugging Face Spaces

1. Create a new `Gradio` Space on Hugging Face.
2. Import or sync this GitHub repository.
3. Hugging Face will detect the root-level `app.py` and `requirements.txt` and build the app automatically.

## Notes

- The app loads the trained assets from `Web-Application-Deployment/model.h5` and `Web-Application-Deployment/tokenizer.pkl`.
- The original notebook and dataset are preserved in `Model-Testing/`.
