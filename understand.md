# IndicConformer ASR Model Analysis Report

## Executive Summary

This report analyzes the AI4Bharat IndicConformer-600M multilingual ASR (Automatic Speech Recognition) model to understand its architecture, file structure, and execution flow. The goal is to identify the essential files needed for a Hindi-only Android implementation.

## Model Overview

**IndicConformer-600M-Multi** is a 600 million parameter multilingual speech-to-text model that supports 22 Indian languages. It uses a hybrid architecture combining:
- **CTC (Connectionist Temporal Classification)** decoding
- **RNNT (Recurrent Neural Network Transducer)** decoding

## Directory Structure Analysis

### 1. Blobs Directory (`blobs/`)

Contains 2.4GB+ of binary model files stored as content-addressable blobs. Key file types:

- **Large model weights** (16MB files): Core neural network parameters
- **Medium weights** (4MB files): Layer-specific parameters  
- **Small weights** (16KB-1MB): Bias vectors, normalization parameters
- **Vocabulary/Config files**: JSON metadata files
- **TensorScript models**: `.ts` files for torch.jit execution

### 2. Assets Directory (`snapshots/.../assets/`)

Contains symbolic links to blobs, organized by model components:

**Core Model Components:**
- `encoder.onnx` - Main audio encoder (2.6MB)
- `ctc_decoder.onnx` - CTC decoder head (23MB)  
- `rnnt_decoder.onnx` - RNN-T decoder
- `joint_enc.onnx`, `joint_pred.onnx`, `joint_pre_net.onnx` - Joint network components
- `preprocessor.ts` - Audio preprocessing (TorchScript)

**Language-Specific Components:**
- `joint_post_net_{lang}.onnx` - One per language (22 files total)
- For Hindi: `joint_post_net_hi.onnx`

**Configuration Files:**
- `vocab.json` - Multilingual vocabulary (contains tokens for all 22 languages)
- `language_masks.json` - Boolean masks to filter vocabulary per language
- `config.json` - Model configuration

## Code Architecture Analysis

### 3 Model Implementations Found:

1. **`model_onnx.py`** - ONNX Runtime implementation (PRIMARY)
2. **`model_onnx_1b_batched_rnnt.py`** - Batched ONNX version
3. **`model_ts.py`** - TorchScript implementation

### Primary Implementation (`model_onnx.py`)

```python
class IndicASRModel(PreTrainedModel):
    def __init__(self, config):
        # Loads ONNX models for each component
        # Loads vocabulary and language masks
    
    def forward(self, wav, lang, decoding='ctc'):
        encoder_outputs = self.encode(wav)
        if decoding == 'ctc':
            return self._ctc_decode(encoder_outputs, lang)
        else:
            return self._rnnt_decode(encoder_outputs, lang)
```

## Your Code Execution Flow

When you run your speech-to-text code:

```python
model = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True)
transcription_ctc = model(wav, "hi", "ctc")
```

### Step-by-Step Execution:

1. **Model Loading** (`AutoModel.from_pretrained`):
   - Downloads/caches model to your local directory
   - Loads `model_onnx.py` (trust_remote_code=True enables this)
   - Initializes `IndicASRModel` with `IndicASRConfig`

2. **Component Loading** (in `__init__`):
   - Loads `preprocessor.ts` using torch.jit.load()
   - Loads ONNX models using onnxruntime.InferenceSession():
     - `encoder.onnx`
     - `ctc_decoder.onnx` 
     - `joint_post_net_hi.onnx` (Hindi-specific)
     - Plus other joint network components
   - Loads `vocab.json` and `language_masks.json`

3. **Audio Processing** (`model(wav, "hi", "ctc")`):
   - **Preprocessing**: `preprocessor.ts` normalizes audio signal
   - **Encoding**: `encoder.onnx` converts audio to hidden representations
   - **CTC Decoding**: `ctc_decoder.onnx` generates character probabilities
   - **Language Filtering**: Applies Hindi language mask to vocabulary
   - **Text Generation**: Maps token IDs to Hindi characters using vocab
   - **Post-processing**: Removes special tokens, formats final text

## Essential Files for Hindi-Only Android App

### Minimal File Set Required:

**Core Model Files:**
1. `encoder.onnx` (2.6MB) - Audio encoder
2. `ctc_decoder.onnx` (23MB) - CTC decoder  
3. `joint_post_net_hi.onnx` (663KB) - Hindi-specific output layer
4. `preprocessor.ts` (varies) - Audio preprocessing

**Configuration Files:**
5. `config.json` (small) - Model configuration
6. `vocab.json` (filtered for Hindi) - Hindi vocabulary only
7. `language_masks.json` (Hindi subset) - Language filtering

**Code Files:**
8. `model_onnx.py` - Main model implementation
9. Modified version removing unused language components

### Size Optimization for Android:

- **Full model**: ~2.4GB (all languages)
- **Hindi-only**: ~26MB (core files only)
- **Space savings**: 98.9% reduction

### Android Implementation Strategy:

1. **Use ONNX Runtime Android**: Replace ONNX Python runtime
2. **Filter vocabulary**: Extract only Hindi tokens (index positions where `language_masks["hi"][i] == true`)
3. **Remove unused languages**: Skip loading 21 other `joint_post_net_*.onnx` files
4. **Optimize preprocessing**: Convert `preprocessor.ts` to Android-compatible format

### Vocabulary Structure for Hindi:

```json
{
  "hi": [
    "<unk>",           // Unknown token (index 0)
    "▁क",             // Hindi characters with word boundary markers
    "▁स", "▁ह", "▁म",  // Most frequent Hindi tokens
    ...                // ~5000 Hindi tokens total
    "|"                // End token (index 256 = BLANK_ID)
  ]
}
```

## Key Technical Details:

- **Sampling Rate**: 16kHz audio input required
- **BLANK_ID**: 256 (used for CTC alignment)
- **SOS Token**: 256 (Start of Sequence for RNNT)
- **Model Type**: "iasr" (registered with transformers)
- **Context Window**: Variable length audio input

## Android Migration Recommendations:

1. **Use CTC decoding only** - Simpler than RNNT, good accuracy
2. **Pre-filter vocabulary** - Create Hindi-only vocab file  
3. **Use ONNX Runtime Mobile** - Optimized for mobile devices
4. **Quantize models** - INT8 quantization for further size reduction
5. **Asset bundling** - Embed models in APK or download on first use

## File Dependencies:

For Hindi CTC decoding, you need these exact files:
- `encoder.onnx` → `ctc_decoder.onnx` → Language filtering → Text output
- `preprocessor.ts` → Audio normalization
- `vocab.json["hi"]` → Token-to-text conversion
- `language_masks.json["hi"]` → Vocabulary filtering

This analysis shows that the full multilingual model can be significantly reduced for Hindi-only usage, making it very suitable for Android deployment.

---

*Report generated by analyzing the IndicConformer model architecture and execution flow.*