
# NetGuard AI
## AI/ML Model Architecture & Technical Documentation

| Document Information | Details |
|---|---|
| Project Name | NetGuard AI |
| Version | 1.0.0 |
| Domain | Artificial Intelligence & Cybersecurity |
| System Type | Intelligent Network Intrusion Detection System |
| ML Architecture | Hybrid Ensemble Learning |
| Deep Learning | Denoising Autoencoder |
| LLM Integration | Qwen |
| Deployment Interface | Streamlit SOC Dashboard |
| Dataset | CIC-IDS2018 |
| Status | Engineering Specification |

---

# 1. Executive Summary

NetGuard AI is an intelligent network security monitoring and intrusion detection platform designed to identify malicious network activities through a hybrid Artificial Intelligence architecture.

The system combines supervised classification, unsupervised anomaly detection, deep learning-based behavioral analysis, and Large Language Model-powered security explanations.

Unlike traditional intrusion detection systems that depend on a single classification algorithm, NetGuard AI employs multiple detection mechanisms to analyze network traffic from different perspectives.

The architecture consists of four primary intelligence components:

1. Random Forest — supervised network traffic classification.
2. Denoising Autoencoder — deep learning-based anomaly detection.
3. Isolation Forest — unsupervised outlier detection.
4. Qwen LLM — contextual threat explanation and security analysis.

The outputs of the detection models are integrated through an ensemble decision mechanism. The resulting security events are presented through a centralized Streamlit-based Security Operations Center (SOC) dashboard.

# 2. Engineering Objectives

The primary engineering objectives are:

- Develop a hybrid ML-based network intrusion detection architecture.
- Detect known malicious traffic using supervised learning.
- Identify abnormal traffic patterns through unsupervised learning.
- Improve detection coverage by combining complementary models.
- Generate understandable security explanations using Qwen.
- Support live network traffic monitoring and flow-based analysis.
- Evaluate model generalization using unseen network traffic.
- Provide an interactive SOC dashboard for security analysis.

# 3. High-Level System Architecture

```text
                  NETWORK ENVIRONMENT
                          |
                          v
                PACKET CAPTURE ENGINE
                       (Scapy)
                          |
                          v
                 NETWORK FLOW EXTRACTION
                          |
                          v
                FEATURE ENGINEERING
                          |
                          v
                 DATA PREPROCESSING
                          |
            +-------------+-------------+
            |             |             |
            v             v             v
       RANDOM FOREST     DAE       ISOLATION FOREST
       Classifier     Anomaly       Outlier
                      Detection    Detection
            |             |             |
            +-------------+-------------+
                          |
                          v
                  SCORE NORMALIZATION
                          |
                          v
                   ENSEMBLE ENGINE
                          |
                          v
                 THREAT CLASSIFICATION
                          |
                 +--------+--------+
                 |                 |
                 v                 v
           SECURITY LOGS      QWEN LLM
                 |           Explanation
                 |                 |
                 +--------+--------+
                          |
                          v
                  STREAMLIT SOC
                    DASHBOARD
```

# 4. Data Engineering Pipeline

## 4.1 Dataset

**Primary Dataset:** CIC-IDS2018

CIC-IDS2018 is used as the primary experimental dataset for developing and evaluating network intrusion detection models.

The dataset contains labeled network traffic records representing benign activities and different categories of cyberattacks.

## 4.2 Data Preprocessing

The preprocessing pipeline is responsible for converting raw network-flow records into consistent numerical feature representations.

Operations include:

- Dataset loading and validation.
- Missing-value handling.
- Infinite-value handling.
- Duplicate record analysis.
- Target-label separation.
- Feature selection.
- Feature scaling.
- Class distribution analysis.
- Training, validation, and testing separation.

## 4.3 Data Leakage Prevention

To ensure reliable evaluation:

- Split the dataset before fitting preprocessing transformations.
- Fit scalers and imputers only on training data.
- Keep validation and test datasets separate.
- Avoid duplicate or overlapping records across evaluation splits.
- Evaluate using unseen data.
- Maintain identical feature definitions during training and inference.

**Important:** Random splitting alone may not adequately test generalization when records from the same capture scenario appear in multiple splits. Scenario-based or time-based testing should also be considered.

# 5. Machine Learning Architecture

## 5.1 Random Forest Classifier

**Learning Paradigm:** Supervised Learning  
**Algorithm:** Random Forest Classifier  
**Primary Responsibility:** Network Traffic Classification

### Technical Description

Random Forest is an ensemble learning algorithm that constructs multiple decision trees and aggregates their predictions to produce a classification result.

In NetGuard AI, it is responsible for learning patterns from labeled network-flow features and identifying traffic that resembles known benign or malicious classes.

### Proposed Hyperparameters

| Parameter | Configuration |
|---|---|
| n_estimators | 200 |
| max_depth | None |
| min_samples_split | 2 |
| min_samples_leaf | 1 |
| max_features | sqrt |
| class_weight | balanced |
| random_state | 42 |
| n_jobs | -1 |

### Model Outputs

- Predicted traffic class.
- Class probability estimates.
- Classification evidence for downstream analysis.

### Engineering Considerations

- Maintain consistent feature ordering.
- Validate probability calibration before using probabilities as ensemble scores.
- Monitor class imbalance.
- Evaluate individual attack categories.
- Save the fitted preprocessing pipeline with the model.

---

## 5.2 Denoising Autoencoder (DAE)

**Learning Paradigm:** Unsupervised / Reconstruction-Based Learning  
**Framework:** PyTorch  
**Primary Responsibility:** Behavioral Anomaly Detection

### Technical Description

A Denoising Autoencoder is a neural network trained to reconstruct input data after controlled corruption has been introduced.

The model learns the underlying structure of the training data. Reconstruction errors can then be used as anomaly indicators.

For network intrusion detection, unusual traffic patterns may produce higher reconstruction errors than patterns represented in the training distribution.

### Proposed Architecture

```text
Input Feature Vector
        |
        v
     Encoder
        |
     128 Neurons
        |
      64 Neurons
        |
      32 Neurons
        |
        v
 Latent Representation
     16 Dimensions
        |
        v
     Decoder
        |
      32 Neurons
        |
      64 Neurons
        |
     128 Neurons
        |
        v
Reconstructed Feature Vector
        |
        v
Reconstruction Error
        |
        v
Anomaly Score
```

### Proposed Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Encoder | 128, 64, 32 |
| Latent Dimension | 16 |
| Decoder | 32, 64, 128 |
| Activation | ReLU |
| Dropout | 0.2 |
| Noise Factor | 0.10 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 128 |
| Epochs | 50 |
| Loss Function | MSE |
| Early Stopping | Enabled |
| Patience | 5 |

### Anomaly Scoring

The reconstruction error can be calculated as:

\[
E(x)=\frac{1}{n}\sum_{i=1}^{n}(x_i-\hat{x}_i)^2
\]

Where:

- \(x\) represents the original input.
- \(\hat{x}\) represents the reconstructed input.
- \(n\) represents the number of input features.

A higher reconstruction error indicates a greater deviation from the patterns learned during training.

### Threshold Selection

The anomaly threshold should be determined using a held-out validation dataset.

A percentile-based threshold, such as the 95th percentile, can be used as an initial experimental setting.

The threshold must subsequently be evaluated using detection rate and false-positive rate.

---

## 5.3 Isolation Forest

**Learning Paradigm:** Unsupervised Machine Learning  
**Algorithm:** Isolation Forest  
**Primary Responsibility:** Statistical Outlier Detection

### Technical Description

Isolation Forest identifies unusual observations by isolating samples through randomly selected features and split values.

Anomalous observations generally require fewer partitioning steps to become isolated.

Within NetGuard AI, Isolation Forest provides an independent anomaly detection perspective that complements the DAE and supervised classifier.

### Proposed Configuration

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| contamination | auto |
| max_samples | auto |
| random_state | 42 |
| n_jobs | -1 |

### Model Outputs

Scikit-learn Isolation Forest provides:

- Prediction labels.
- Anomaly scores.
- Decision function values.

The output must be transformed into a consistent risk-score representation before ensemble integration.

---

# 6. Hybrid Ensemble Intelligence

## 6.1 Architectural Purpose

The ensemble detection engine combines evidence from multiple ML models to generate a unified network threat assessment.

Each component contributes different information:

| Model | Detection Perspective |
|---|---|
| Random Forest | Learned attack classification |
| DAE | Reconstruction-based anomaly detection |
| Isolation Forest | Outlier-based anomaly detection |

The objective is to reduce dependence on a single model and improve the overall detection strategy.

## 6.2 Proposed Initial Weights

| Model | Weight |
|---|---:|
| Random Forest | 0.50 |
| Denoising Autoencoder | 0.25 |
| Isolation Forest | 0.25 |
| Total | 1.00 |

These weights are initial engineering assumptions, not experimentally established optimal values.

## 6.3 Score Normalization

The three models generate different output types.

Therefore, their outputs cannot safely be averaged directly.

Before fusion:

1. Convert Random Forest outputs into an appropriate malicious-risk score.
2. Transform DAE reconstruction errors into calibrated anomaly scores.
3. Convert Isolation Forest outputs into calibrated anomaly scores.
4. Ensure that higher scores consistently represent higher risk.
5. Validate the calibration using held-out data.

## 6.4 Weighted Fusion

After normalization, the conceptual fusion equation is:

\[
S_{ensemble} =
0.50S_{RF}+
0.25S_{DAE}+
0.25S_{IF}
\]

Where:

- \(S_{RF}\) = normalized Random Forest risk score.
- \(S_{DAE}\) = normalized DAE anomaly score.
- \(S_{IF}\) = normalized Isolation Forest anomaly score.

## 6.5 Threat Decision Layer

The ensemble engine produces a unified risk score.

The proposed decision categories are:

| Category | Interpretation |
|---|---|
| BENIGN | Traffic classified as low risk |
| SUSPICIOUS | Uncertain or intermediate risk |
| ATTACK | Traffic classified as high risk |

Decision thresholds must be determined using validation results.

A suspicious classification should be retained for analyst review rather than automatically treated as a confirmed attack.

# 7. Qwen LLM Integration

## 7.1 Model Information

**Model:** Qwen2.5-1.5B-Instruct  
**Model Type:** Large Language Model  
**Primary Responsibility:** Security Explanation and Analyst Assistance

### Technical Role

Qwen acts as the natural-language explanation layer of NetGuard AI.

It receives structured detection evidence from the ML pipeline and converts it into understandable security analysis.

The LLM is not the primary packet classifier. The ML detection engine remains responsible for generating the original prediction.

## 7.2 Expected Capabilities

- Explain suspicious network activities.
- Summarize detected threat indicators.
- Describe the predicted attack category.
- Interpret model-generated risk scores.
- Provide investigation recommendations.
- Generate concise SOC analyst reports.

## 7.3 Fine-Tuning Strategy

**Proposed Method:** Low-Rank Adaptation (LoRA)

LoRA enables parameter-efficient adaptation of a pretrained language model by training additional low-rank parameters instead of updating all base-model weights.

### Proposed Training Configuration

| Parameter | Value |
|---|---|
| Fine-Tuning Method | LoRA |
| Epochs | 3 |
| Learning Rate | 0.0002 |
| Batch Size | 2 |
| Gradient Accumulation | 8 |
| Maximum Sequence Length | 1024 |

### Training Requirements

- Prepare cybersecurity instruction-response examples.
- Validate the quality of training labels.
- Create independent training and validation splits.
- Record the base model and tokenizer revisions.
- Evaluate the fine-tuned adapter against the original model.
- Save the adapter and training configuration.

### Output Structure

A generated security explanation should contain:

1. Alert Summary
2. Predicted Threat Category
3. Risk Assessment
4. Supporting Evidence
5. Recommended Investigation Steps

**Reliability Principle:** Qwen must explain the evidence provided by the detection pipeline. It must not invent packet observations or present uncertain predictions as confirmed attacks.

---

# 8. Model Evaluation Framework

Model evaluation is essential for determining whether the architecture performs reliably on unseen network traffic.

## 8.1 Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of positive predictions |
| Recall | Ability to identify malicious samples |
| F1-Score | Balance between precision and recall |
| Confusion Matrix | Class-wise prediction analysis |
| ROC-AUC | Ranking performance across thresholds |
| False Positive Rate | Frequency of benign traffic flagged as malicious |
| False Negative Rate | Frequency of attacks missed by the model |

## 8.2 Attack-Wise Evaluation

Performance should be measured separately for different attack categories.

This helps identify whether a model performs well across all attack types or only on dominant classes.

## 8.3 Unseen Data Evaluation

The final evaluation should use data that has not influenced:

- Model training.
- Hyperparameter selection.
- Feature selection.
- Threshold selection.
- Model calibration.

This provides a more realistic estimate of generalization performance.

## 8.4 Model Comparison

The evaluation report should compare:

- Random Forest performance.
- DAE anomaly detection performance.
- Isolation Forest performance.
- Combined ensemble performance.
- Detection latency.
- Memory and computational requirements.

No performance figures should be reported without experimental results.

---

# 9. Live Network Monitoring Architecture

## 9.1 Packet Capture

**Proposed Technology:** Scapy

The monitoring component captures network packets from an authorized network interface.

## 9.2 Flow Extraction

Captured packets are processed into network-flow records.

Flow extraction should define:

- Source and destination IP addresses.
- Source and destination ports.
- Transport protocol.
- Flow start and end times.
- Packet and byte counts.
- Required statistical flow features.

## 9.3 Real-Time Detection Pipeline

```text
Packet Capture
      |
      v
Flow Extraction
      |
      v
Feature Validation
      |
      v
Preprocessing
      |
      v
Model Inference
      |
      v
Ensemble Decision
      |
      v
Threat Alert
      |
      v
Security Logging
      |
      v
SOC Dashboard
```

## 9.4 Monitoring Requirements

- Configurable network interface.
- Flow timeout handling.
- Packet capture error handling.
- Feature schema validation.
- Model inference error handling.
- Timestamped security events.
- Controlled log retention.
- Monitoring status indicators.

The proposed dashboard refresh interval is three seconds. Actual detection latency depends on flow extraction and processing time.

---

# 10. Model Deployment and Artifact Management

## 10.1 Model Artifact Structure

```text
models/
│
├── random_forest.pkl
│
├── dae.pth
│
├── isolation_forest.pkl
│
└── qwen_adapter/
```

## 10.2 Artifact Requirements

Every model artifact should be associated with:

- Model version.
- Training dataset version.
- Feature schema.
- Preprocessing configuration.
- Hyperparameters.
- Training date.
- Evaluation metrics.
- Dependency versions.

Only trusted model artifacts should be loaded, especially when using Python pickle-based serialization.

# 11. SOC Dashboard Architecture

**Framework:** Streamlit

The SOC dashboard provides a centralized security monitoring interface.

### Core Modules

**1. Network Monitoring**
- Live packet activity.
- Flow statistics.
- Traffic overview.

**2. Threat Detection**
- Benign traffic count.
- Suspicious traffic count.
- Detected attack count.
- Threat score visualization.

**3. Model Analytics**
- Model prediction analysis.
- Attack-wise statistics.
- Evaluation metrics.
- Ensemble results.

**4. Qwen Security Intelligence**
- Threat explanations.
- Alert summaries.
- Investigation recommendations.

**5. Security Logs**
- Timestamped events.
- Prediction records.
- Detection evidence.
- Monitoring status.

# 12. Security and Reliability Considerations

The system should follow these engineering principles:

- Process only network traffic that the operator is authorized to monitor.
- Protect sensitive traffic information.
- Avoid unnecessary packet-payload storage.
- Validate incoming feature values.
- Handle malformed and incomplete flows.
- Prevent model failures from crashing the dashboard.
- Keep raw model predictions separate from generated explanations.
- Do not automatically block network traffic based solely on an LLM response.
- Record model and configuration versions for reproducibility.

# 13. Recommended Project Structure

```text
NetGuardAI/
│
├── dashboard.py
├── model.yaml
├── MODEL_DOCUMENTATION.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── test/
│
├── models/
│   ├── random_forest.pkl
│   ├── dae.pth
│   ├── isolation_forest.pkl
│   └── qwen_adapter/
│
├── src/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── detection/
│   ├── ensemble/
│   ├── qwen/
│   └── monitoring/
│
├── logs/
│
├── reports/
│
└── tests/
```

This is a recommended structure. It should be adapted to the actual repository rather than creating duplicate modules unnecessarily.

# 14. Implementation Validation Checklist

Before considering the system complete, verify:

- [ ] Dataset preprocessing is reproducible.
- [ ] Training and testing splits are independent.
- [ ] Random Forest artifact loads successfully.
- [ ] DAE architecture matches its trained checkpoint.
- [ ] Isolation Forest artifact loads successfully.
- [ ] Model outputs are normalized before fusion.
- [ ] Ensemble thresholds are validated.
- [ ] Qwen base model loads successfully.
- [ ] LoRA fine-tuning is implemented and evaluated.
- [ ] Live-flow features match the training schema.
- [ ] Offline and live predictions are clearly distinguished.
- [ ] Unseen-data evaluation is documented.
- [ ] Security logs preserve detection evidence.
- [ ] Dashboard handles inference and capture errors.

# 15. Conclusion

NetGuard AI presents a hybrid AI-driven approach to network intrusion detection by combining supervised learning, deep learning, unsupervised anomaly detection, and Large Language Model-based security explanations.

The architecture is designed to analyze network traffic from complementary perspectives, consolidate detection evidence through ensemble learning, and communicate security findings through an interactive SOC dashboard.

Its effectiveness must ultimately be demonstrated through reproducible experiments, unseen-data evaluation, reliable live-flow integration, and validated Qwen fine-tuning.

---

**NetGuard AI**  
*Hybrid AI-Powered Network Threat Detection and Security Intelligence*
