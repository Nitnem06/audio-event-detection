# Audio Event Detection Pipeline

## Architecture: Two-Stage Cascade Detector

### Stage 1 — Energy Gate (Rule-Based)
A percentile-based RMS threshold eliminates background-only windows
before they reach the classifier. Zero parameters, <1ms per window.

### Stage 2 — Calibrated SVM Classifier
- **Features**: 66-dim vector (MFCCs + delta + delta² + spectral stats)
- **Model**: RBF-SVM with Platt scaling for calibrated probabilities
- **Size**: < 500KB (well under 10MB limit)
- **Imbalance handling**: Balanced class weights (no data augmentation artifacts)

### Signal Analysis
Spectral subtraction denoising estimates the noise floor from the 
quietest 10th-percentile frames and subtracts it in frequency domain.

### Imbalanced Data Strategy
1. Balanced class weights in SVM (mathematically equivalent to oversampling)
2. Negative undersampling at 5:1 ratio
3. Threshold optimization: sweep over [0.1, 0.95] to maximize event-level F1

### Metrics
- Primary: Event-level F1 (IoU ≥ 0.3 match)
- Secondary: Frame-level F1, AUC-ROC, Precision/Recall
- Latency: Mean inference time per window (ms)