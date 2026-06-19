import gradio as gr
from transformers import pipeline

# Sentiment Analysis Model
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

# Zero-Shot Document Classification Model
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

# Candidate document classes
LABELS = [
    "Technology",
    "Sports",
    "Politics",
    "Business",
    "Education",
    "Health",
    "Entertainment",
    "Science"
]


def analyze_text(text):

    if not text.strip():
        return "Please enter some text.", ""

    # Sentiment Analysis
    sentiment_result = sentiment_pipeline(text)[0]

    sentiment_output = (
        f"Sentiment: {sentiment_result['label']}\n"
        f"Confidence: {sentiment_result['score']:.4f}"
    )

    # Document Classification
    classification_result = classifier(
        text,
        candidate_labels=LABELS
    )

    document_output = (
        f"Category: {classification_result['labels'][0]}\n"
        f"Confidence: {classification_result['scores'][0]:.4f}"
    )

    return sentiment_output, document_output


with gr.Blocks(title="Sentiment & Document Classifier") as demo:

    gr.Markdown(
        "# Sentiment Analysis and Document Classification\n"
        "Using Foundation Models from Hugging Face"
    )

    input_text = gr.Textbox(
        lines=8,
        label="Enter Document/Text"
    )

    analyze_btn = gr.Button("Analyze")

    sentiment_box = gr.Textbox(
        label="Sentiment Analysis Result"
    )

    classification_box = gr.Textbox(
        label="Document Classification Result"
    )

    analyze_btn.click(
        fn=analyze_text,
        inputs=input_text,
        outputs=[sentiment_box, classification_box]
    )

demo.launch()