# EcoVision AI — Final Test Evaluation Report (Phase 7)

**Selected Model:** `exp_02_resnet18_class_weighted` (Epoch 14 best checkpoint)  
**Evaluated Checkpoint:** [best_model.pth](file:///D:/EcoVision/experiments/exp_02_resnet18_class_weighted/checkpoints/best_model.pth)  
**Production Copy:** [best_model.pth](file:///D:/EcoVision/models/checkpoints/best_model.pth)  
**Test Dataset:** [test.csv](file:///D:/EcoVision/data/splits/test.csv) (`379` untouched images; evaluated **once** with zero training/tuning on test data)

---

## 1. Overall Test Metrics

| Metric | Value |
|---|---:|
| **Test Accuracy** | **`92.88%`** (`0.928760`, `352 / 379` correct) |
| **Macro Precision** | `93.33%` (`0.933260`) |
| **Macro Recall** | `92.68%` (`0.926750`) |
| **Macro F1** | **`92.83%`** (`0.928330`) |
| **Weighted Precision** | `93.31%` (`0.933105`) |
| **Weighted Recall** | `92.88%` (`0.928760`) |
| **Weighted F1** | **`92.93%`** (`0.929339`) |
| **Misclassified Images** | `27 / 379` (`7.12%`) |

The primary performance target of `>= 85%` test accuracy is **achieved** (`92.88%`).

---

## 2. Per-Class Test Performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `cardboard` | `1.0000` | `0.9333` | `0.9655` | 60 |
| `paper` | `0.9551` | `0.9551` | `0.9551` | 89 |
| `trash` | `0.9500` | `0.9048` | `0.9268` | 21 |
| `plastic` | `0.9420` | `0.8904` | `0.9155` | 73 |
| `glass` | `0.9306` | `0.8933` | `0.9116` | 75 |
| `metal` | `0.8219` | `0.9836` | `0.8955` | 61 |

---

## 3. Validation vs. Test Generalization Comparison

| Metric | Validation (`379` imgs) | Test (`379` imgs) | Delta (Test − Val) |
|---|---:|---:|---:|
| Accuracy | `91.29%` | `92.88%` | `+1.59%` |
| Macro Precision | `91.62%` | `93.33%` | `+1.71%` |
| Macro Recall | `90.55%` | `92.68%` | `+2.13%` |
| Macro F1 | `91.03%` | `92.83%` | `+1.80%` |
| Weighted F1 | `91.30%` | `92.93%` | `+1.63%` |

**Generalization Analysis:**  
Test metrics slightly exceed validation metrics across every aggregate measure (`+1.59%` accuracy, `+1.80%` macro F1), indicating **no overfitting** to the validation set and confirming that the class-weighted ResNet18 model generalizes reliably to unseen images.

---

## 4. Confusion Matrix & Error Analysis

- **Confusion Matrix:** [confusion_matrix.png](file:///D:/EcoVision/reports/evaluation/confusion_matrix.png) | [confusion_matrix.csv](file:///D:/EcoVision/reports/evaluation/confusion_matrix.csv)
- **Misclassified Samples:** [misclassified_images.csv](file:///D:/EcoVision/reports/evaluation/misclassified_images.csv) | [misclassified_images.json](file:///D:/EcoVision/reports/evaluation/misclassified_images.json)
- **Training Curves:** [loss_curve.png](file:///D:/EcoVision/reports/evaluation/loss_curve.png) | [accuracy_curve.png](file:///D:/EcoVision/reports/evaluation/accuracy_curve.png)

### Key Confusion Patterns (`27` Errors)
1. **`glass` → `metal` (6 errors) & `plastic` → `metal` (3 errors):** Specular reflections on transparent/glossy surfaces frequently resemble metallic sheen, lowering `metal` precision to `0.8219` even though `metal` recall is `0.9836` (`60/61`).
2. **`plastic` → `glass` (4 errors) & `glass` → `plastic` (2 errors):** Clear plastic bottles and clear glass bottles share similar shape and transparency cues.
3. **`cardboard` → `paper` (3 errors):** Flat or light-colored cardboard shares texture with heavy paper.

---

## 5. Hardware & Evaluation Timing

- **Evaluation Duration:** `25.82s` for `379` images (`~68.1 ms/image` on CPU, `batch_size=16`)
- **Device:** `cpu` (`11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz`)
- **OS / Runtime:** `Windows-11-10.0.26200-SP0`, Python `3.13.5`, PyTorch `2.16.0+cpu`
- **Machine-Readable Outputs:** [test_metrics.json](file:///D:/EcoVision/reports/evaluation/test_metrics.json), [test_metrics.csv](file:///D:/EcoVision/reports/evaluation/test_metrics.csv), [classification_report.txt](file:///D:/EcoVision/reports/evaluation/classification_report.txt)
