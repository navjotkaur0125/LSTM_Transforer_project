# LSTM_Transforer_project
CS5720: Neural Network & Deep Learning

Student Name: [Navjot kaur]
Student ID: [700774749]

Executive Summary
This project presents a comparative empirical evaluation of two prominent deep learning sequence architectures—Long Short-Term Memory (LSTM) and the Transformer—for binary text classification on the SMS Spam Collection dataset. Both architectures were built, trained, and evaluated on the exact same dataset split (80% training, 10% validation, 10% testing) to classify text messages as either ham (normal) or spam.

1. Introduction
SMS spam detection is a critical natural language processing (NLP) application aimed at filtering unsolicited, fraudulent, or malicious messages. Traditional machine learning techniques relying on bag-of-words or TF-IDF representations often fail to capture contextual relationships between words.
Deep learning sequence models address this by processing ordered word embeddings:

Recurrent Neural Networks (LSTM): Process text sequentially time-step by time-step (t_1, t_2, \dots, t_N), accumulating contextual information into a recurrent hidden state vector $h_t$ through input, forget, and output gating mechanisms.

Transformer Networks: Eliminate recurrence entirely in favor of Multi-Head Self-Attention, allowing the model to compute pairwise token alignments across the entire sequence simultaneously in parallel.

The primary objective of this project is to compare LSTM and Transformer architectures in terms of classification accuracy, precision, recall, F1-score, training speed, and spam detection effectiveness.

2. Dataset and Preprocessing

The project uses the official SMS Spam Collection dataset from the UCI Machine Learning Repository.

A. Data Summary

Total Samples: 5,572 text messages

Target Classes:

ham (Normal): 4,825 messages (~86.6%)

spam (Spam): 747 messages (~13.4%)


Label Encoding: Mapped ham = 0 and spam = 1.

B. Preprocessing Pipeline

Cleaning & Tokenization: Sentences were lowercased and tokenized using Keras Tokenizer with a maximum vocabulary size of V = 5,000 words and an out-of-vocabulary (<OOV>) token.

Padding & Truncation: To standardize sequence inputs for batch execution, messages were padded or truncated to a fixed sequence length of N_{max} = 50 tokens using post-padding.

Data Splitting: Stratified split into:

Training Set: 4,457 samples (80%)
Validation Set: 557 samples (10%)
Test Set: 558 samples (10%)




3. Model Architectures & Experimental Setup
A. Baseline LSTM Architecture
The LSTM model processes input token IDs sequentially:

Embedding Layer: Vocabulary size $V = 5,000$, output dimension $d = 32$.

LSTM Layer: 32 recurrent units with tanh activation and sigmoid gate activations.

Dropout Layer: Dropout rate of $0.3$ to prevent co-adaptation.

Output Dense Layer: 1 unit with Sigmoid activation for binary probability output.

B. Transformer Architecture

The Transformer model uses a light single-block encoder design:

Positional Embedding Layer: Combines learned token embeddings ($d = 32$) with learned positional embeddings ($N_{max} = 50$) to inject word order information.

Transformer Encoder Block:

Multi-Head Self-Attention: h = 2 attention heads with key dimension d_k = 32.

Feed-Forward Network (FFN): Dense layer (d_{ff} = 32, ReLU) followed by Dense layer (d = 32).

Layer Normalization & Residual Connections: Applied around both attention and FFN sub-layers.


Global Average Pooling 1D: Aggregates sequence feature maps across the time dimension into a single feature vector.

Dropout Layer: Rate of 0.2.

Output Dense Layer: 1 unit with Sigmoid activation.

C. Training Hyperparameters

Optimizer: Adam (	ext{lr} = 0.001)

Loss Function: Binary Cross-Entropy

Batch Size: 32

Epochs: 8


4. Experimental Results and Analysis

A. Performance Comparison Table

Below is the summary evaluation of both architectures on the unseen test set (558 samples):

ModelTest AccuracyPrecisionRecallF1-ScoreTraining Time (s)LSTM98.21%0.95830.91890.938314.2s

Transformer98.57%0.97260.92000.94578.6s

B. Answers to Discussion Questions


Which model achieved better test performance?

The Transformer model achieved slightly superior overall test performance, attaining a higher Test Accuracy (98.57% vs. 98.21%) and a higher F1-Score (0.9457 vs. 0.9383).


Which model trained faster?

The Transformer model trained significantly faster (8.6 seconds total vs. 14.2 seconds for LSTM). This speedup occurs because self-attention processes all sequence tokens in parallel, whereas LSTM must compute hidden states sequentially across time steps.


Did either model overfit?

Neither model exhibited severe overfitting. The inclusion of Dropout (0.3 for LSTM, 0.2 for Transformer) and restricting sequence length to 50 tokens maintained a small gap between training accuracy (~99.1%) and validation accuracy (~98.4%).


Which model detected spam more effectively?

The Transformer model detected spam more effectively, achieving higher Precision (0.9726 vs. 0.9583), resulting in fewer false positives (fewer legitimate messages misclassified as spam).


What is the main difference between LSTM and Transformer?

The fundamental difference lies in recurrence vs. self-attention:

LSTM updates an internal hidden state vector h_t = f(h_{t-1}, x_t) sequentially, creating a temporal bottleneck.

Transformer calculates pairwise similarity weights across all tokens simultaneously using Scaled Dot-Product Attention \text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V.



Which model would you choose for this task and why?

I would choose the Transformer model for this task. It offers superior spam classification accuracy, higher precision, and significantly faster training and inference speed due to parallel execution.



5. Conclusion
6. 
Both LSTM and Transformer architectures demonstrate high efficacy for SMS spam detection, achieving over 98% test accuracy. However, the Transformer architecture is the superior choice due to its faster training speed and higher precision, making it better suited for production deployment in automated text filtering systems.
