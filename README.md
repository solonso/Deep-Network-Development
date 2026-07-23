## Deep Network Development

This repository contains my implementations for the **Deep Network Development** course. The work focuses on understanding, implementing, and evaluating deep neural networks in PyTorch. It includes two homeworks, one larger assignment, and the coding part of the final exam.

### **Contents**

- **Image Colorization**  
  `Image_Colorization.ipynb`
- **Simplified Object Detection + YOLO fine-tuning**  
  `Simplified_Object_Detection.ipynb`
- **Image Captioning with Attention**  
  `Image_Captioning.ipynb`
- **Exam – Custom Multi-Modal Network Architecture**  
  `Solomon_Chibuzo_Nwafor_EXAM_2025_12_16_12_00_12_30-1.ipynb`

---

## Image Colorization (CNN vs FCN)

**Goal**  
Colorize grayscale CIFAR‑10 images and compare a convolutional model to a fully connected baseline.

**Key ideas**
- Dataset built from CIFAR‑10 with a custom `GrayscaleToColorDataset` returning `(1×H×W)` grayscale as input and `(3×H×W)` RGB as target.
- Two models:
  - `ColorizationCNN`: encoder–decoder with Conv2d, ConvTranspose2d, BatchNorm, Dropout, skip connections, and final sigmoid to output RGB.
  - `ColorizationLinear`: two fully connected layers mapping flattened grayscale to flattened RGB.
- Training:
  - MSE loss, Adam optimizers, early stopping based on validation loss.
  - Separate training for CNN and FCN, saving `best_cnn.pth` and `best_fcn.pth`.
- Evaluation and analysis:
  - Loss curves for train/val for both models (log-scale).
  - Test losses show **CNN ≪ FCN** (CNN around 0.0056 vs FCN around 0.016).
  - Qualitative comparison plots: grayscale input, CNN prediction, FCN prediction, ground truth, with per-image loss.
  - Feature map visualization for CNN and first-layer weight visualization for FCN to interpret learned structure.

  <p align="center">
    <img src="assets/Image_Colorization_28.png" alt="Colorization Results Comparison" width="80%">
  </p>

**How to run**
- Open the notebook and run all cells in order.  
- Requirements (Python + PyTorch stack):
  - `torch`, `torchvision`, `torchsummary`, `matplotlib`, `seaborn` (for plots).  
- The notebook automatically downloads CIFAR‑10 into `./data`.

---

## Simplified Object Detection and YOLO Fine‑Tuning

**Goal**  
Build a full single‑object detection pipeline from scratch on a synthetic dataset, then fine‑tune YOLO on the same data and compare performance.

**Data pipeline**
- Foreground objects: three custom images
  - `3D_Lidar.png`
  - `realsense_RGBD.png`
  - `Stepper_motor.png`
- Backgrounds:
  - Downloaded using `icrawler` with GoogleImageCrawler into a `background` folder (urban city scenes).
- Synthetic dataset:
  - `createDataset()` composes objects onto random backgrounds at random locations.
  - Resizes images to 640×640 and writes labels in **YOLO format**:  
    `class_id x_center y_center width height` (normalized).
  - Train/val/test sizes: 5000 / 1000 / 200.
  - Directory layout:
    - `dataset/background/train/{images,labels}`
    - `dataset/background/val/{images,labels}`
    - `dataset/background/test/{images,labels}`

**Custom PyTorch detector**
- Dataset:
  - `ObjectDetectionDataset` reads images and YOLO labels, returning `(image_tensor, bbox_tensor[4], class_id)`.
  - Normalization uses ImageNet mean/std.
- Model:
  - `CustomModel` is a CNN backbone with 5 Conv–BN–ReLU–MaxPool blocks (up to 512 channels).
  - Shared conv features feed:
    - Classification head: AdaptiveAvgPool → MLP → 3 class logits.
    - Bounding box head: Conv layers + AdaptiveAvgPool → MLP → 4 normalized bbox coordinates.
- Training:
  - Losses: `CrossEntropyLoss` for classes, `HuberLoss` for bbox regression.
  - Combined loss: weighted sum of classification + scaled bbox loss; Adam optimizer with weight decay.
  - Early stopping based on weighted validation loss; best model saved as `best_model.pth`.
  - Training history stored in `training_history.pkl`.
- Results:
  - Training converges in ~20–27 epochs with very low cls and bbox losses and no sign of overfitting.
  - Evaluation metrics on test set:
    - Precision, recall, F1‑score (overall and per class).
    - Mean IoU, `mAP@0.5` via `torchmetrics` detection API.
    - Reported metrics: all classes near perfect classification (F1 ≈ 1.0), mean IoU ≈ 0.74, `mAP@0.5 ≈ 0.92`.
  - Visualizations:
    - Batch visualization with ground‑truth boxes and class labels.
    - Test predictions overlaying predicted vs ground‑truth boxes with IoU and confidence annotations.

  <p align="center">
    <img src="assets/Simplified_Object_Detection_47.png" alt="Object Detection Test Predictions" width="80%">
  </p>

**YOLO fine‑tuning**
- Data config:
  - `data.yaml` generated under `dataset/` with absolute paths to train/val/test and class names.
- Training:
  - Ultralytics YOLO v8 nano (`yolov8n.pt`) fine‑tuned via `yolo detect mode=train ...`.
  - Training curves and metrics saved under `runs/detect/train3`.
- Evaluation:
  - `YOLO(...).val()` on validation split.
  - Reported metrics (per class and overall): precision ≈ 1.0, recall ≈ 1.0, `mAP50 ≈ 0.995`, `mAP50–95 ≈ 0.995`.
  - Inference on test images with visual inspection of detections.

**How to run**
- Install:
  - `torch`, `torchvision`, `icrawler`, `rembg`, `Pillow`, `torchmetrics[detection]`, `ultralytics`, `matplotlib`, `seaborn`.
- Ensure object PNGs and `background/` images are present (paths in the notebook use absolute locations under your home directory; update if you run on another machine).
- Run cells in order:
  1. Generate synthetic dataset.
  2. Train custom detector and evaluate.
  3. Generate `data.yaml`, train YOLO, and run evaluation/inference.

---

## Image Captioning with Encoder–Decoder + Attention

**Goal**  
Train an image captioning model with an encoder–decoder architecture and attention on the **Flickr8k** dataset, then compare it with a pre‑trained captioning model.

**High‑level design**
- Data:
  - Flickr8k downloaded from Kaggle.
  - Each image has 5 captions; the notebook treats captions as separate samples while tracking all references for BLEU computation.
  - Custom dataset and DataLoader handle:
    - Image preprocessing and resizing.
    - Text tokenization, vocabulary building with pruning of rare words to limit vocab size.
    - Special tokens (start/end/pad/unk).
- Model:
  - CNN encoder (e.g., based on a pretrained backbone such as ResNet) that is **fine‑tuned** rather than frozen.
  - RNN decoder with word embeddings, recurrent layer (GRU/LSTM), and **attention mechanism** over spatial encoder features.
  - Greedy decoding used for caption generation in evaluation.
- Training and evaluation:
  - Cross‑entropy loss over sequences with masking for padding.
  - Optimizer such as Adam, with regularization (dropout, weight decay) and early stopping.
  - Logging of:
    - Training and validation losses.
    - BLEU‑1/2/3/4 scores on validation/test sets, using all 5 reference captions per image.
  - Qualitative results:
    - Example images with ground‑truth captions and model‑generated captions.
    - Attention heatmaps showing where the model focuses for each generated word.

    <p align="center">
      <img src="assets/Image_Captioning_34.png" alt="Attention Heatmaps" width="80%">
    </p>
- Comparison with a pre‑trained model:
  - Loads an existing captioning model from Hugging Face (e.g., BLIP or ViT‑GPT2 variant).
  - Generates captions on the same test images and compares:
    - BLEU scores.
    - Sample captions and qualitative alignment with images.
    - Differences in fluency, detail, and robustness.

**How to run**
- Dependencies:
  - `torch`, `torchvision`, `torchaudio`, `nltk`, `matplotlib`, and Kaggle CLI for dataset download; likely `transformers` and related libraries for the pre‑trained model.
- Configure Kaggle credentials as in the notebook if you run on a new machine.
- Run the notebook sections in order:
  - Data download and preprocessing.
  - Vocabulary and tokenization.
  - Model definition, training, and BLEU evaluation.
  - Attention visualization and pre‑trained model comparison.

---

## Exam – Custom Multi‑Modal Architecture Implementation

**Goal**  
Implement a specified multi‑modal neural network architecture in PyTorch under exam conditions, obeying strict layer‑count and shape constraints.

**Architecture summary**
- Text branch:
  - `Embedding` → `Linear` → `GRU` → `Linear` → `LSTM` → `GRU` → `Linear` → reshape to `(N, 2, 17, 17)`.
- Image branch:
  - `InstanceNorm2d` → `ConvTranspose2d` → `Conv2d` → `AvgPool2d` → `InstanceNorm2d` → `Conv2d`.
- Fusion:
  - Concatenate along the channel dimension to produce final output of shape `(N, 9, 17, 17)`.
- The notebook includes an automated checker (`torch.fx`‑based) that counts operations (`InstanceNorm2d`, `Conv2d`, `ConvTranspose2d`, `AvgPool2d`, `Embedding`, `Linear`, `GRU`, `LSTM`, `reshape`, `cat`) and validates exact counts and output shape.

**Result**
- My `CustomModel` implementation passes all checks:
  - Correct layer types and counts.
  - Correct tensor shapes through the forward pass.
  - Final output shape `(1, 9, 17, 17)` as required.

---

## Environment and Reproducibility

- **Core stack**
  - Python 3.x
  - PyTorch and TorchVision with GPU support (CUDA on local GPU or server where available).
- **Common Python packages**
  - `matplotlib`, `seaborn`, `numpy`, `Pillow`
  - Task‑specific: `icrawler`, `rembg`, `torchmetrics`, `ultralytics`, `nltk`, Kaggle CLI, and possibly `transformers` for pre‑trained captioning.

For each notebook, run all cells from top to bottom after adjusting any absolute file paths (e.g., image directories, Kaggle token location) to match your environment.
