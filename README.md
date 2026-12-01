# Improving Activity Recognition by Considering Sensor Channel Reliability

### Key Concepts

The practical application of Human Activity Recognition (HAR) based on multi-channel time-series data from wearable sensors is simultaneously hindered by measurement errors and inter-subject variability. This work investigates under what types and degrees of data quality degradation a separately trained, channel-level reliability gate improves classification robustness. The objective is both to quantify the improvement achievable with the method and to explore in which cases the detection of faulty channels actually leads to more accurate activity recognition.

Experiments were conducted on the **MHEALTH** and **PAMAP2** datasets using a **1D Convolutional Neural Network (1D-CNN)** and a **Temporal Convolutional Network (TCN)**. Primary evaluation was performed via **leave-one-subject-out (LOSO)** cross-validation, involving ten and eight subjects, respectively. Results from four random initializations were averaged per subject, and uncertainty was characterized based on variability across test subjects.

Classifiers trained on clean data were evaluated under varying intensities of Gaussian noise, intermittent data dropouts, and complete channel failures. Placed before the classifier input, the gate is a compact neural network that estimates the reliability of individual channels based on temporal signal statistics and weights the classifier's input accordingly. The gate was trained using synthetically generated quality target values. Un-gated baseline models, as well as a fixed quality rule calibrated on the training data, served as benchmarks.

The largest improvement was observed under severe noise affecting individual channels of the MHEALTH dataset. The gate increased the `macro-F1` score of the 1D-CNN by an average of **13.49 percentage points** and that of the TCN by **9.04 percentage points**, consistently across both architectures and all ten test subjects. Furthermore, the learned gate outperformed the fixed rule-based baseline by **3.43** and **3.93 percentage points**, respectively. Under milder noise and brief data dropouts, however, no consistent improvement in classification accuracy was observed.

The conducted investigations confirmed substantial improvements under heavy noise that appeared consistently across subjects and both classifier architectures. At the same time, it was demonstrated that accurate estimation of channel quality alone is not necessarily sufficient to improve activity recognition performance.

---

### Repository Structure & Execution Pipeline

The repository is organized into parallel, modular pipelines for the **MHEALTH** (21 channels, 50 Hz) and **PAMAP2** (37 channels, 100 Hz) benchmarks:

1. **Data Preprocessing & Windowing:**
   * `mhealth_pipeline.py` — Segments and standardizes MHEALTH inertial sensor streams into 5.12-second windows (256 samples).
   * `pamap2_pipeline.py` — Segments, interpolates, and standardizes PAMAP2 sensor streams into 5.12-second windows (512 samples).

2. **Baseline Classifier Training:**
   * `train_mhealth_1dcnn_baseline.py` & `train_mhealth_tcnn_baseline.py` — Trains un-gated 1D-CNN and TCN models on MHEALTH using LOSO cross-validation.
   * `train_pamap2_1dcnn_baseline.py` & `train_pamap2_tcnn_baseline.py` — Trains un-gated 1D-CNN and TCN models on PAMAP2 using LOSO cross-validation.

3. **Channel Reliability Gating & Robustness Benchmarks:**
   * `mhealth_reliability_gate.py` & `pamap2_reliability_gate.py` — Trains the channel-wise MLP reliability gate on synthetic degradation targets and evaluates gated inference.
   * `mhealth_robustness_benchmark.py` & `pamap2_robustness_benchmark.py` — Evaluates baseline models, learned reliability gates, and rule-based weighting across multiple corruption types and severity levels.

4. **Result Aggregation:**
   * `aggregate_mhealth_gate_results.py` & `aggregate_pamap2_gate_results.py` — Aggregates per-subject, multi-seed metrics, macro-F1 differences, and confidence intervals.

---

### Acknowledgment & Funding

<p align="left">
  <img src="https://palyazat.uni-obuda.hu/wp-content/uploads/2025/06/image-4.png" alt="EKÖP University Research Scholarship Program Logo" width="320"/>
</p>

This research was carried out within the framework and with the professional support of the **University Research Scholarship Program (EKÖP-26-2)** of the Ministry of Culture and Innovation / Ministry of Science and Technology, financed from the **National Research, Development and Innovation Fund (NKFIH)**.
