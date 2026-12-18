# EcoVision AI — Project Plan

**Project Name:** EcoVision AI  
**Title:** AI-Based Smart Waste Classification System  
**Workspace:** Repository root (`EcoVision`)  
**Target Classes (6):** `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`  
**Primary Performance Goal:** Target >= 85% test accuracy (if achievable through valid experimentation; never fabricated).

---

## Hardware & Environment Summary (Phase 1 Audit)

- **OS:** Windows 11 Home Single Language (64-bit, `10.0.26200`)
- **CPU:** 11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz (4 cores, 8 logical processors)
- **RAM:** ~7.65 GB total (`8,022,520 KB`), ~1.32 GB free at audit time
- **GPU / CUDA:** No NVIDIA GPU detected (`nvidia-smi` unavailable; `torch.cuda.is_available() == False`)
- **Disk Space:** Data drive (`247.12 GB` free); OS drive (`9.11 GB` free)
- **Python:** `3.14.3` (default) and `3.13` available
- **Pre-installed Packages (Python 3.14):** `torch 2.11.0+cpu`, `Flask 3.1.3`, `scikit-learn 1.8.0`, `matplotlib 3.10.8`, `seaborn 0.13.2`, `pillow 12.2.0`, `numpy 2.4.3`, `pytest 9.2.0`, `python-dotenv 1.2.4`
- **Missing Packages (Python 3.14):** `torchvision`, `opencv-python`
- **Torch Hub Cache:** Empty (`~/.cache/torch/hub/checkpoints` had no cached weights at audit time)

---

## Phased Development Roadmap

1. **Phase 1 — Project Setup, Folder Structure, Hardware & Environment Audit** *(Current)*
2. **Phase 2 — Dataset Inspection, Integrity Checks, Duplicates & Class Distribution**
3. **Phase 3 — Dataset Preparation, Reproducible Splitting & Preprocessing**
4. **Phase 4 — Model Architecture & Training Pipeline**
5. **Phase 5 — Baseline Model Training (ResNet18)**
6. **Phase 6 — Controlled Experiments & Model Optimization**
7. **Phase 7 — Final Model Selection & Untouched Test Evaluation**
8. **Phase 8 — Reusable Inference Pipeline**
9. **Phase 9 — Flask Backend & API Development**
10. **Phase 10 — Frontend Dashboard & Image Upload**
11. **Phase 11 — Live Webcam Integration**
12. **Phase 12 — Prediction History & CSV Export**
13. **Phase 13 — Automated Testing & Bug Fixing**
14. **Phase 14 — Browser Testing, Responsive Design & UI Refinement**
15. **Phase 15 — Documentation, Final Audit & GitHub Readiness**
