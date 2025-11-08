# 🧠 Single Image Super-Resolution (SISR) using Deep Learning

## 📘 Overview

This project implements a **Deep Learning-based Single Image
Super-Resolution (SISR)** pipeline that enhances low-resolution images
into high-resolution outputs using a fully convolutional neural
architecture with **PixelShuffle upscaling**.

------------------------------------------------------------------------

## 🏗️ Core Architecture & Theoretical Foundation

### 🔄 End-to-End Super-Resolution Pipeline

``` mermaid
flowchart TD
    A[Low-Resolution Input<br/>48×48×3] --> B[Feature Extraction Block]
    B --> C[Non-linear Mapping Block]
    C --> D[Reconstruction Block]
    D --> E[PixelShuffle Upscaling]
    E --> F[High-Resolution Output<br/>192×192×3]
    
    B --> B1[CustomConvReLU 9×9]
    B1 --> B2[CustomConvReLU 9×9]
    B2 --> B3[CustomConvReLU 9×9]
    
    C --> C1[CustomConvReLU 1×1]
    C1 --> C2[CustomConvReLU 1×1]
    
    D --> D1[CustomConv 5×5]
    D1 --> D2[Channel Expansion]
```

------------------------------------------------------------------------

## 🏗️ Deep Neural Architecture

### 1️⃣ Feature Extraction Block (F₁)

``` mermaid
sequenceDiagram
    participant Input as LR Input (48×48×3)
    participant Conv1 as Conv9×9 + ReLU
    participant Conv2 as Conv9×9 + ReLU
    participant Conv3 as Conv9×9 + ReLU
    participant Output as Feature Maps (48×48×64)

    Input->>Conv1: 3 channels → 64 channels
    Conv1->>Conv2: Extract local features
    Conv2->>Conv3: Multi-scale representation
    Conv3->>Output: Enhanced feature maps
```

**Mathematical Foundation:**

    F₁(Y) = σ(W₁₃ * σ(W₁₂ * σ(W₁₁ * Y + B₁₁) + B₁₂) + B₁₃)

Where: - `Y`: Low-resolution input\
- `W₁ᵢ`: Learnable 9×9 kernels\
- `B₁ᵢ`: Learnable biases\
- `σ`: ReLU activation

------------------------------------------------------------------------

### 2️⃣ Non-linear Mapping Block (F₂)

``` mermaid
sequenceDiagram
    participant Input as Feature Maps (48×48×64)
    participant Conv1 as Conv1×1 + ReLU
    participant Conv2 as Conv1×1 + ReLU
    participant Output as Mapped Features (48×48×32)

    Input->>Conv1: 64 channels → 32 channels
    Note over Conv1: Channel-wise transformation
    Conv1->>Conv2: Non-linear mapping
    Note over Conv2: High-dimensional projection
    Conv2->>Output: Compact representation
```

**Purpose:** Transform features to high-dimensional space using 1×1
convolutions for efficient cross-channel communication.

------------------------------------------------------------------------

### 3️⃣ Reconstruction Block (F₃ + PixelShuffle)

``` mermaid
sequenceDiagram
    participant Input as Mapped Features (48×48×32)
    participant Conv as Conv5×5
    participant PS as PixelShuffle
    participant Output as HR Image (192×192×3)

    Input->>Conv: 32 channels → 48 channels
    Note over Conv: 48 = 3 × 4² (prep for upscaling)
    Conv->>PS: Rearrange channels to spatial
    PS->>Output: 4× upscaled HR image
```

**PixelShuffle Operation:**

    Input: 48×48×48 → Output: 192×192×3
    Transformation: Rearrange 48 channels into 4×4×3 spatial blocks

------------------------------------------------------------------------

## 📊 Training Protocol

### 1️⃣ Data Preparation Flow

``` mermaid
sequenceDiagram
    participant HR as HR Images (Flickr2K)
    participant Crop as Random Cropping
    participant LR as LR Patches
    participant Model as SR Model
    participant Loss as MSE Optimization

    HR->>Crop: Extract 192×192 patches
    Crop->>LR: Generate 48×48 LR counterparts
    LR->>Model: Forward pass
    Model->>Loss: Compare with HR ground truth
    Loss->>Model: Backward pass + Adam update
```

### 2️⃣ Model Optimization Flow

``` mermaid
sequenceDiagram
    participant Init as Weight Initialization
    participant F1 as Feature Extraction
    participant F2 as Non-linear Mapping
    participant F3 as Reconstruction
    participant Update as Parameter Update

    Init->>F1: Kaiming Uniform init
    F1->>F2: Multi-scale features
    F2->>F3: High-dimension mapping
    F3->>Update: Compute gradients
    Update->>F1: Backpropagation flow
```

------------------------------------------------------------------------

## 🎯 Evaluation Framework

### 1️⃣ Quantitative Assessment Protocol

``` mermaid
sequenceDiagram
    participant TestSet as Test Images
    participant Bicubic as Bicubic Upscale
    participant Model as SR Model
    participant Metrics as PSNR/SSIM
    participant Visual as Quality Analysis

    TestSet->>Bicubic: Generate baseline
    TestSet->>Model: Super-resolve
    Bicubic->>Metrics: Calculate baseline metrics
    Model->>Metrics: Calculate model metrics
    Metrics->>Visual: Comparative analysis
```

### 2️⃣ Perceptual Quality Pipeline

``` mermaid
sequenceDiagram
    participant Input as LR Input
    participant Bicubic as Bicubic 4×
    participant SRModel as Our Model
    participant GT as Ground Truth
    participant Human as Visual Inspection

    Input->>Bicubic: Traditional upscaling
    Input->>SRModel: Deep learning upscaling
    Bicubic->>Human: Edge smoothing artifacts
    SRModel->>Human: Sharp edges + texture
    GT->>Human: Reference comparison
```

------------------------------------------------------------------------

## 🔬 Mathematical Foundation

**Loss Function:**

    L(θ) = (1/N) ∑‖F(Yᵢ; θ) - Xᵢ‖²

**Optimizer:**

    Adam: θₜ₊₁ = θₜ - α ⋅ m̂ₜ / (√v̂ₜ + ε)
    α = 1e-4, β₁ = 0.9, β₂ = 0.999

### Multi-Scale Receptive Fields

-   **9×9 kernels:** Local texture capture\
-   **1×1 kernels:** Global context aggregation\
-   **5×5 kernels:** Multi-scale fusion

------------------------------------------------------------------------

## 👥 Development Team

| Name | GitHub Profile |
| :------------------- | :------------------------------------------------------ |
| **Mahim Yadav** | [@mahimyadav2006](https://github.com/mahimyadav2006) |
| **Abhay** | [@abhayiitj2027](https://github.com/abhayiitj2027) |
| **Amit Kumar** | [@amitkumar8178](https://github.com/amitkumar8178) |
| **Drish Mahajan** | [@DrishMahajan05](https://github.com/DrishMahajan05) |
| **Saksham Vijay** | [@Sakshamvijay-078](https://github.com/Sakshamvijay-078) |

------------------------------------------------------------------------

## 🧩 References

-   Dong et al., *Image Super-Resolution Using Deep Convolutional
    Networks (SRCNN)*, IEEE 2014\
-   Shi et al., *Real-Time Single Image and Video Super-Resolution Using
    an Efficient Sub-Pixel Convolutional Neural Network*, CVPR 2016
