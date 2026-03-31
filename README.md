# Local Sentiment Analysis Engine

This project is a local Machine Learning web application built with Python, Hugging Face `transformers`, and `gradio`. It downloads and runs a natural language processing model entirely locally, featuring a custom web interface for real-time text classification.

## Model Details
* **Task:** Sentiment Analysis (Positive/Negative text classification)
* **Model:** `distilbert-base-uncased-finetuned-sst-2-english`
* **Source:** Hugging Face Model Hub

## Hardware Optimization 🚀
This application is explicitly programmed to detect and utilize NVIDIA CUDA-enabled GPUs (specifically optimized for an **NVIDIA GeForce GTX 1080**). By mapping the pipeline to `device=0`, the application successfully offloads tensor computations from the CPU to the dedicated VRAM, resulting in near-instantaneous inference times and preventing system bottlenecks.

## Setup & Installation

**1. Clone or Download the Repository**
Ensure you have Python installed on your local machine. Navigate to the project directory in your terminal.

**2. Install PyTorch with CUDA Support**
To utilize the GPU hardware acceleration, you must install the CUDA-specific version of PyTorch before installing the other requirements:
```bash
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)