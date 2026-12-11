# IndicLLM - Hallucination and Bias Detection Framework

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E)
![NLP](https://img.shields.io/badge/Domain-NLP-blue)
![Responsible AI](https://img.shields.io/badge/Responsible-AI-green)

## Project Overview

A research-oriented AI framework for hallucination detection,
truthfulness classification and multilingual stereotype-bias
detection using machine learning and deep learning.

## Key Features

- Hallucination detection using HaluEval
- Truthfulness classification using TruthfulQA
- English and Hindi bias detection using IndiBias
- Traditional machine learning and transformer-based models
- Group-aware data splitting
- Multi-seed experimental evaluation
- Hyperparameter configuration
- Siamese neural architectures
- Automated bias evaluation reports

## Model Architectures

| Model | Architecture |
|---|---|
| Logistic Regression | Traditional Machine Learning |
| Linear SVM | Support Vector Machine |
| BiLSTM | Bidirectional LSTM |
| XLM-RoBERTa | Multilingual Transformer |
| Hybrid Model | XLM-RoBERTa + CNN + BiLSTM |

## Datasets

| Dataset | Application |
|---|---|
| TruthfulQA | Truthfulness Classification |
| HaluEval | Hallucination Detection |
| IndiBias | Multilingual Bias Detection |

Raw datasets are excluded from the repository.
Download them from their original providers and configure
the dataset paths in the respective config.py files.

## Technology Stack

Python, PyTorch, Hugging Face Transformers, Scikit-learn,
NumPy, Pandas, SciPy, XLM-RoBERTa and SentencePiece.

## Project Structure

- indicllm_kaggle_hallucination/ - Hallucination and truthfulness
- indibias_bias_only_fixed/ - Multilingual bias detection
- requirements.txt - Project dependencies

Each module contains independent data preprocessing,
model architectures, training and evaluation scripts.

## Installation

```powershell
git clone https://github.com/samarth2524-dot/IndicLLM-Hallucination-Bias-Detection.git
cd IndicLLM-Hallucination-Bias-Detection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Hallucination Detection

```powershell
cd indicllm_kaggle_hallucination
python main.py --help
```

## Bias Detection

From the repository root:

```powershell
cd indibias_bias_only_fixed
python main.py --help
```

## Research Applications

- Large Language Model Evaluation
- Responsible Artificial Intelligence
- Multilingual Natural Language Processing
- Hallucination Detection
- Social Bias Classification
- AI Safety Research

## Hardware Requirements

CPU for traditional machine learning models.
CUDA-enabled GPU recommended for deep learning and
transformer-based model training.

## Project Status

Model architectures, training pipelines and evaluation
implementations are available. Trained checkpoints and
verified benchmark results are not currently included.

## Disclaimer

This project is intended for educational and research purposes.

