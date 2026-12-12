
import os
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import plotly.express as px
import plotly.graph_objects as go

from PIL import Image
from torchvision import models, transforms, datasets


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "raw", "color")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")

MODEL_PATH = os.path.join(MODEL_DIR, "best_resnet18.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(
    page_title="Plant Disease AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F5F8F5;
}

[data-testid="stSidebar"] {
    background-color: #173D32;
}

[data-testid="stSidebar"] * {
    color: #F3F8F3 !important;
}

[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E5ECE6;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #173D32;
    margin-bottom: 5px;
}

.subtitle {
    color: #708278;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    color: #173D32;
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E5ECE6;
    height: 100%;
}

.info-label {
    color: #78877D;
    font-size: 13px;
}

.info-value {
    color: #173D32;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

.info-description {
    color: #829087;
    font-size: 12px;
    margin-top: 5px;
}

div[data-testid="stFileUploader"] {
    background: white;
    border-radius: 14px;
    padding: 15px;
}

.stButton > button {
    background-color: #246B50;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: 600;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #174B38;
    color: white;
}

hr {
    border-color: #E1EAE2;
}
</style>
""", unsafe_allow_html=True)


def asset_path(folder, filename):
    return os.path.join(folder, filename)


def display_class_name(name):
    return name.replace("___", " - ").replace("_", " ")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    dataset = datasets.ImageFolder(DATA_DIR)
    class_names = dataset.classes

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, class_names


inference_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(model, image, class_names):
    image = image.convert("RGB")
    input_tensor = inference_transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=min(5, len(class_names))
    )

    predictions = []

    for probability, index in zip(
        top_probabilities.cpu().tolist(),
        top_indices.cpu().tolist()
    ):
        predictions.append({
            "class": class_names[index],
            "confidence": probability
        })

    return predictions


def load_csv(filename):
    path = asset_path(REPORT_DIR, filename)

    if os.path.exists(path):
        return pd.read_csv(path)

    return None


def show_image(filename, caption=None):
    path = asset_path(OUTPUT_DIR, filename)

    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.info(f"Image not found: {filename}")


def page_header(title, description):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value, description):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-label">{label}</div>
            <div class="info-value">{value}</div>
            <div class="info-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


try:
    model, class_names = load_model()
    model_status = True
    model_error = None
except Exception as error:
    model_status = False
    model_error = str(error)
    model = None
    class_names = []


with st.sidebar:
    st.markdown("## 🌿 Plant Disease AI")
    st.caption("Deep Learning Classification System")

    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Disease Detection",
            "Model Analytics",
            "Error Analysis"
        ]
    )

    st.divider()

    st.markdown("### Model Information")
    st.write("Architecture: ResNet18")
    st.write("Classes: 38")
    st.write("Framework: PyTorch")

    if model_status:
        st.success("Model Loaded")
    else:
        st.error("Model Not Loaded")

    st.divider()
    st.caption("Plant Disease Classification | 2026")


if selected_page == "Overview":

    page_header(
        "Plant Disease AI Dashboard",
        "Intelligent plant leaf disease classification powered by deep learning."
    )

    if not model_status:
        st.error(model_error)

    st.markdown('<div class="section-title">Project Performance</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card("Test Accuracy", "96.94%", "Performance on test dataset")

    with col2:
        metric_card("Total Classes", "38", "Plant disease categories")

    with col3:
        metric_card("Test Images", "8,146", "Total evaluation samples")

    with col4:
        metric_card("Best Validation", "97.29%", "Best validation accuracy")

    st.markdown('<div class="section-title">Model Evaluation</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        metric_card("Macro F1-score", "95.78%", "Balanced class-level performance")

    with col2:
        metric_card("Weighted F1-score", "96.96%", "Weighted classification performance")

    st.markdown('<div class="section-title">Training Performance</div>', unsafe_allow_html=True)
    show_image("training_curves.png", "Training and Validation Curves")

    st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        show_image("sample_images.png", "Sample Dataset Images")

    with col2:
        show_image("class_distribution.png", "Class Distribution")


elif selected_page == "Disease Detection":

    page_header(
        "Disease Detection",
        "Upload a plant leaf image and let the trained ResNet18 model analyze it."
    )

    if not model_status:
        st.error(model_error)
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("### Uploaded Image")
            st.image(image, use_container_width=True)

        with col2:
            st.markdown("### Prediction Results")

            if st.button("Analyze Image", use_container_width=True):

                with st.spinner("Analyzing image..."):
                    predictions = predict_image(
                        model,
                        image,
                        class_names
                    )

                best_prediction = predictions[0]

                st.success("Analysis completed")

                st.markdown("#### Predicted Class")
                st.markdown(
                    f"### {display_class_name(best_prediction['class'])}"
                )

                confidence = best_prediction["confidence"]

                st.metric(
                    "Model Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.progress(float(confidence))

                st.markdown("#### Top 5 Predictions")

                prediction_df = pd.DataFrame(predictions)
                prediction_df["class"] = prediction_df["class"].apply(
                    display_class_name
                )
                prediction_df["confidence"] = (
                    prediction_df["confidence"] * 100
                )

                prediction_df.columns = [
                    "Predicted Class",
                    "Confidence (%)"
                ]

                st.dataframe(
                    prediction_df,
                    use_container_width=True,
                    hide_index=True
                )

                fig = px.bar(
                    prediction_df,
                    x="Confidence (%)",
                    y="Predicted Class",
                    orientation="h",
                    text_auto=".2f",
                    color="Confidence (%)",
                    color_continuous_scale=["#B8D9C5", "#246B50"]
                )

                fig.update_layout(
                    height=350,
                    showlegend=False,
                    yaxis={"categoryorder": "total ascending"},
                    plot_bgcolor="white",
                    paper_bgcolor="white"
                )

                st.plotly_chart(fig, use_container_width=True)

                st.caption(
                    "Predictions are model outputs and should be treated "
                    "as decision-support information, not a confirmed diagnosis."
                )

    else:
        st.info("Upload a leaf image to start classification.")


elif selected_page == "Model Analytics":

    page_header(
        "Model Analytics",
        "Detailed evaluation metrics and visual analysis of the trained model."
    )

    st.markdown("### Classification Metrics")

    metric_data = pd.DataFrame({
        "Metric": [
            "Macro Precision",
            "Macro Recall",
            "Macro F1-score",
            "Weighted Precision",
            "Weighted Recall",
            "Weighted F1-score"
        ],
        "Score": [
            0.9530,
            0.9684,
            0.9578,
            0.9725,
            0.9694,
            0.9696
        ]
    })

    fig = px.bar(
        metric_data,
        x="Metric",
        y="Score",
        text_auto=".2%",
        color="Score",
        color_continuous_scale=["#B8D9C5", "#246B50"]
    )

    fig.update_layout(
        yaxis_range=[0, 1],
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Confusion Matrix")

    col1, col2 = st.columns(2)

    with col1:
        show_image(
            "confusion_matrix.png",
            "Confusion Matrix"
        )

    with col2:
        show_image(
            "normalized_confusion_matrix.png",
            "Normalized Confusion Matrix"
        )

    st.markdown("### Training Curves")
    show_image("training_curves.png")


elif selected_page == "Error Analysis":

    page_header(
        "Error Analysis",
        "Investigating misclassifications and identifying challenging disease categories."
    )

    error_df = load_csv("class_error_analysis.csv")

    if error_df is not None:

        if "Error Rate" in error_df.columns:

            error_df = error_df.sort_values(
                "Error Rate",
                ascending=False
            )

            st.markdown("### Classes with Highest Error Rates")

            fig = px.bar(
                error_df.head(10),
                x="Error Rate",
                y="Class",
                orientation="h",
                text="Error Rate",
                color="Error Rate",
                color_continuous_scale=["#E8C9A6", "#B85C38"]
            )

            fig.update_traces(
                texttemplate="%{x:.1%}",
                textposition="outside"
            )

            fig.update_layout(
                height=500,
                yaxis={"categoryorder": "total ascending"},
                xaxis_tickformat=".0%",
                plot_bgcolor="white",
                paper_bgcolor="white",
                showlegend=False
            )

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Class Error Statistics")

        st.dataframe(
            error_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("class_error_analysis.csv was not found.")

    st.markdown("### Misclassified Samples")
    show_image(
        "misclassified_samples.png",
        "Examples of Misclassified Images"
    )

    st.markdown("### Detailed Corn Disease Analysis")
    show_image(
        "corn_northern_leaf_blight_errors.png",
        "Corn Northern Leaf Blight Misclassification Analysis"
    )

    misclassified_df = load_csv("misclassified_images.csv")

    if misclassified_df is not None:
        st.markdown("### Misclassified Image Records")

        st.dataframe(
            misclassified_df.head(100),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Misclassified image records are not available.")


st.sidebar.divider()
st.sidebar.caption("Built with Streamlit, PyTorch and ResNet18")
