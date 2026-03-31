import gradio as gr
from transformers import pipeline
import torch

# 1. Hardware Optimization: Check for the GTX 1080
# Device 0 refers to the first GPU. -1 refers to the CPU.
device = 0 if torch.cuda.is_available() else -1

if device == 0:
    print("✅ GPU detected! Utilizing NVIDIA GTX 1080...")
else:
    print("⚠️ GPU not detected. Falling back to CPU...")

# 2. Download and Load the Model
print("Downloading and loading the DistilBERT model from Hugging Face...")
# We pass the 'device' argument to ensure the model loads into your GPU's VRAM
classifier = pipeline(
    "sentiment-analysis", 
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=device
)
print("✅ Model loaded successfully!")

# 3. Define the Prediction Logic
def analyze_sentiment(text):
    if not text.strip():
        return "Please enter text.", 0.0
    
    # Run the model on the input text
    result = classifier(text)[0]
    
    # Extract the label (POSITIVE/NEGATIVE) and format the confidence score
    label = result['label']
    confidence = round(result['score'] * 100, 2)
    
    return label, confidence

# 4. Build a Polished Web Interface using Gradio Blocks
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 Local Sentiment Analysis Engine")
    gr.Markdown("This web interface runs entirely locally. It downloads the `DistilBERT` model from Hugging Face and processes text using the local system's GPU.")
    
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(
                label="Input Text", 
                placeholder="Enter a product review, sentence, or paragraph here...", 
                lines=5
            )
            analyze_btn = gr.Button("Analyze Sentiment", variant="primary")
        
        with gr.Column():
            output_label = gr.Textbox(label="Detected Sentiment")
            output_score = gr.Number(label="Confidence Score (%)")
    
    # Connect the button to the function, mapping the inputs and outputs
    analyze_btn.click(
        fn=analyze_sentiment, 
        inputs=input_text, 
        outputs=[output_label, output_score]
    )

# 5. Launch the Local Server
if __name__ == "__main__":
    demo.launch()