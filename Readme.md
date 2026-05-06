# 🧠 Autism Detection using Deep Learning & Explainable AI

A deep learning-based medical imaging project for **Autism Spectrum Disorder (ASD) detection** using facial images.

This project combines:

* CNN architectures
* Ensemble learning
* Explainable AI (Grad-CAM)
* Local vs Global facial analysis
* Eye-region feature extraction

The goal is to build a reliable and interpretable ASD screening system.

---

# 🚀 Features

* ✅ Multiple Deep Learning Architectures
* ✅ CNN vs Transformer Benchmarking
* ✅ Weighted Ensemble Learning
* ✅ Explainable AI using Grad-CAM
* ✅ Local (Eye-based) vs Global (Full-face) Analysis
* ✅ MediaPipe Eye Region Extraction
* ✅ Medical Screening Focus (FN Reduction)
* ✅ High Accuracy with Strong Generalization

---

# 📊 Model Performance

| Model           | Test Accuracy |
| --------------- | ------------- |
| ResNet-18       | 96.41%        |
| DenseNet-121    | 96.99%        |
| EfficientNet-B1 | 97.80%        |
| ConvNeXt-Tiny   | 97.57%        |
| ViT-B/16        | 96.29%        |
| Swin-T          | 94.90%        |
| DeiT-S          | 90.96%        |

---

# 🏆 Final Ensemble (v1)

## Models Used

* DenseNet-121
* EfficientNet-B1
* ConvNeXt-Tiny

## Ensemble Strategy

Weighted Soft Voting

```python
Final_Probability =
  0.515 × DenseNet +
  0.336 × EfficientNet +
  0.149 × ConvNeXt
```

## Final Results

* ✅ Accuracy: **99.07%**
* ✅ F1 Score: **0.9907**
* ✅ AUC-ROC: **0.9995**
* ✅ False Negatives (FN): **0**

---

# 🔍 Explainable AI (Grad-CAM)

Grad-CAM was used to analyze which facial regions different models focus on.

| Model           | Primary Focus             |
| --------------- | ------------------------- |
| DenseNet-121    | Eyes                      |
| EfficientNet-B1 | Full Face / Balanced      |
| ConvNeXt-Tiny   | Cheeks / Global Structure |
| ViT-B16         | Distributed Attention     |
| Swin-T          | Broader Facial Regions    |

## Observation

Different architectures learn different facial representations, motivating the ensemble design.

---

# 👁️ Local vs Global Modeling

## Global Models

Models trained on full facial images:

* DenseNet-121
* EfficientNet-B1
* ConvNeXt-Tiny

## Local Models

Eye-focused models trained on cropped eye regions:

* eye_full
* eye_left
* eye_right

---

# 👁️ Eye Experiment

Eye regions were extracted using **MediaPipe Face Mesh** landmarks.

| Eye Model            | Test Accuracy |
| -------------------- | ------------- |
| Both Eyes (eye_full) | 96.41%        |
| Left Eye             | 93.97%        |
| Right Eye            | 94.67%        |

## Conclusion

* Eyes are highly informative for ASD detection
* Full facial context provides better performance
* Autism detection requires both local and global features

---

# 🛠️ Technologies Used

* Python
* PyTorch
* OpenCV
* MediaPipe
* Grad-CAM
* NumPy
* Matplotlib
* Scikit-learn

---

# 📂 Project Structure

```bash
Auti_Detect/
│
├── dataset/
├── weights/
├── results/
├── gradcam/
├── eye_crops/
│
├── train.py
├── ensemble_v1.py
├── ensemble_v2.py
├── eye_crop_train.py
├── gradcam_analysis.py
├── predict.py
│
├── models.py
├── utils.py
└── README.md
```

---

# 📈 Research Contributions

* Comparative benchmarking of CNN and Transformer architectures for ASD detection
* Feature-guided ensemble design using Grad-CAM
* Local vs Global facial feature analysis
* Eye-region based ASD detection using MediaPipe
* Clinically reliable ensemble with **FN = 0**

---

# 🔮 Future Work

* Integration with clinical questionnaire datasets (AQ-10)
* ASD severity/stage prediction
* Real-time ASD screening application
* Clinical recommendation system

---

# 📜 License

This project is intended for academic and research purposes only.

---

# 👨‍💻 Author

**Anurag Pratap Singh**
B.Tech CSE (AI & ML)
Galgotias University
