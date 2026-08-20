# Transfer Learning Explorer 📉

Interactive visualizer for transfer learning
strategies — feature extraction vs fine-tuning,
layer freezing and domain adaptation.

## Live Demo
[Click here](YOUR_STREAMLIT_URL)

## Features
- 5 pretrained models: VGG16, ResNet50,
  MobileNetV2, InceptionV3, EfficientNetB0
- Layer architecture diagrams
- Training simulation per strategy
- Layer freezing visualizer with boundary
- Accuracy vs freeze % curve
- Strategy × Model comparison heatmap
- Domain similarity matrix
- Strategy selection guide
- Real-world use case examples
- Fine-tuning code recipe
- Interview Q&A

## Tools Used
- Python, Streamlit, NumPy, Plotly, Pandas

## How to Run Locally
pip install streamlit numpy plotly pandas
streamlit run app.py
