# Your MemoCMT Checkpoint - Complete Summary

## ✅ What You Have

You successfully trained a **MemoCMT model** for multimodal emotion recognition!

**Checkpoint Location**: 
```
/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/
```

**Model Architecture**:
- **Type**: MemoCMT (Cross-Modal Transformer)
- **Text Encoder**: BERT (768-dim, frozen)
- **Audio Encoder**: HuBERT Base (768-dim, frozen)
- **Fusion**: Cross-modal attention (768-dim)
- **Output**: 4 emotion classes

**Training Details**:
- Dataset: ESD (Emotion Speech Dataset)
- Emotions: Anger (0), Happiness (1), Sadness (2), Neutral (3)
- Batch size: 1
- Optimizer: Adam (lr=0.0001)
- Best checkpoint saved at epoch with highest validation accuracy

---

## 📁 New Files Created for You

I've created several files to help you use your checkpoint:

### Documentation
1. **QUICK_START.md** ⭐ - Start here! Quick commands to get going
2. **USE_CHECKPOINT_GUIDE.md** - Comprehensive usage guide
3. **CHECKPOINT_SUMMARY.md** - This file

### Scripts
4. **scripts/inference.py** ⭐ - Main inference script for predictions
5. **scripts/test_checkpoint.py** - Verify checkpoint works correctly
6. **run_inference.sh** - Convenient bash wrapper

### Examples
7. **example_usage.py** - Python code examples
8. **batch_template.csv** - Template for batch processing

---

## 🚀 Quick Start (3 Commands)

### 1️⃣ Activate Environment
```bash
conda activate MemoCMT
```

### 2️⃣ Test Your Checkpoint
```bash
cd /projects/p32826/MemoCMT/scripts
python test_checkpoint.py
```

### 3️⃣ Run Inference
```bash
# Single file
python inference.py \
  -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  -a /path/to/audio.wav \
  -t "text transcript" \
  -p

# Or use the helper script
cd /projects/p32826/MemoCMT
./run_inference.sh predict audio.wav "text transcript"
```

---

## 🎯 Common Use Cases

### Use Case 1: Evaluate Model Performance
**Goal**: Check how well your model performs on the test set

```bash
cd /projects/p32826/MemoCMT/scripts
python eval.py \
  -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  -cm
```

**Output**: 
- Balanced Accuracy (BACC)
- Accuracy (ACC)
- Macro F1
- Weighted F1
- Confusion matrix PNG

---

### Use Case 2: Predict Single Audio File
**Goal**: Get emotion prediction for one audio file

```bash
cd /projects/p32826/MemoCMT/scripts
python inference.py \
  -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  -a /path/to/your/audio.wav \
  -t "The text transcript or description" \
  -p
```

**Output**:
```
Predicted Emotion: Happiness
Confidence: 87.34%

Probability Distribution:
  Anger       : 2.15%
  Happiness   : 87.34%
  Sadness     : 3.21%
  Neutral     : 7.30%
```

---

### Use Case 3: Batch Process Multiple Files
**Goal**: Process many audio files at once

**Step 1**: Create a CSV file with your data:
```csv
audio_path,text
/data/audio1.wav,"I am so happy today"
/data/audio2.wav,"This makes me angry"
/data/audio3.wav,"I feel sad and alone"
```

**Step 2**: Run batch inference:
```bash
cd /projects/p32826/MemoCMT/scripts
python inference.py \
  -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  -b your_data.csv \
  -p
```

**Output**: `your_data_predictions.csv` with emotions and probabilities added

---

### Use Case 4: Use in Python Script
**Goal**: Integrate model into your own code

```python
import sys
sys.path.append('/projects/p32826/MemoCMT/scripts')
from inference import MemoCMTInference

# Initialize once
model = MemoCMTInference(
    checkpoint_path='/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424'
)

# Use many times
result = model.predict(
    audio_path='audio.wav',
    text='transcript',
    return_probs=True
)

print(f"Emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']:.2%}")

# Batch processing
results = model.predict_batch(
    audio_paths=['audio1.wav', 'audio2.wav'],
    texts=['text1', 'text2']
)
```

See `example_usage.py` for more examples!

---

### Use Case 5: Advanced - Direct PyTorch Usage
**Goal**: Maximum control and customization

```python
import torch
import sys
sys.path.append('/projects/p32826/MemoCMT/src')

from configs.base import Config
from models import networks

# Load config and model
cfg = Config()
cfg.load('/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/cfg.log')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = getattr(networks, cfg.model_type)(cfg)
model.to(device)

# Load checkpoint
checkpoint = torch.load(
    '/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/weights/best_acc/checkpoint_0.pth',
    map_location=device
)
model.load_state_dict(checkpoint['state_dict_network'])
model.eval()

# Prepare inputs (your preprocessing code here)
input_ids = ...  # Shape: [batch, 297]
audio = ...      # Shape: [batch, 128000]

# Inference
with torch.no_grad():
    logits, embeddings, text_norm, audio_norm = model(input_ids, audio)
    probs = torch.nn.functional.softmax(logits, dim=1)
    predictions = torch.argmax(probs, dim=1)
```

---

## 🔧 Helper Script Usage

I created a convenient bash script for common operations:

```bash
cd /projects/p32826/MemoCMT

# Test checkpoint
./run_inference.sh test

# Evaluate on test set
./run_inference.sh eval

# Single prediction
./run_inference.sh predict audio.wav "text transcript"

# Batch prediction
./run_inference.sh batch data.csv
```

---

## 📊 Understanding Your Model

### Input Requirements

**Audio**:
- Format: WAV (recommended), MP3, etc.
- Sample rate: 16kHz (will be resampled if different)
- Channels: Mono (stereo will be converted)
- Max length: 128,000 samples (~8 seconds)
- Longer audio is truncated, shorter is padded

**Text**:
- Required (multimodal model needs both audio and text)
- Can be: transcript, description, or related text
- Max length: 297 tokens
- Automatically tokenized with BERT tokenizer

### Output

The model outputs:
- **Predicted emotion**: One of [Anger, Happiness, Sadness, Neutral]
- **Confidence**: Probability of predicted class (0-100%)
- **Probabilities**: Distribution across all 4 emotions

**Emotion Mapping**:
- Class 0 → Anger
- Class 1 → Happiness
- Class 2 → Sadness
- Class 3 → Neutral

---

## 🎓 Model Details

### Architecture Components

1. **Text Encoder (BERT)**
   - Dimension: 768
   - Frozen during training (not fine-tuned)
   - Extracts semantic features from text

2. **Audio Encoder (HuBERT)**
   - Type: HuBERT Base
   - Dimension: 768
   - Frozen during training
   - Extracts acoustic features from audio

3. **Cross-Modal Fusion**
   - Text-to-Audio attention
   - Audio-to-Text attention
   - Fusion dimension: 768
   - Multi-head attention (8 heads)

4. **Classification Head**
   - Linear layers: 768 → 128 → 4
   - Dropout: 0.05
   - LeakyReLU activation
   - Output: 4 emotion classes

### Training Configuration

From your `cfg.log`:
```
Model: MemoCMT
Optimizer: Adam (lr=0.0001)
Loss: CrossEntropyLoss
Batch size: 1
Epochs: 100
Dataset: ESD
Text freeze: True
Audio freeze: True
Dropout: 0.05
```

---

## 📈 Next Steps

### 1. Verify Your Model
```bash
cd /projects/p32826/MemoCMT/scripts
python test_checkpoint.py
```

### 2. Evaluate Performance
```bash
python eval.py -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 -cm
```

### 3. Try Inference
```bash
python inference.py \
  -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  -a /path/to/audio.wav \
  -t "transcript" \
  -p
```

### 4. Deploy or Export
- Export to ONNX for production
- Create REST API with Flask/FastAPI
- Integrate into larger system
- Fine-tune on your own dataset

---

## 🆘 Troubleshooting

### Environment Issues

**Problem**: `ModuleNotFoundError: No module named 'transformers'`

**Solution**:
```bash
conda activate MemoCMT
pip install -r /projects/p32826/MemoCMT/requirements.txt
```

---

**Problem**: Environment not found

**Solution**:
```bash
cd /projects/p32826/MemoCMT
conda env create -f environment.yml
conda activate MemoCMT
pip install -r requirements.txt
```

---

### Model Issues

**Problem**: "Checkpoint not found"

**Solution**: Verify path
```bash
ls -la /projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/weights/best_acc/
```

---

**Problem**: "CUDA out of memory"

**Solution**: Use CPU
```bash
python inference.py ... --device cpu
```

---

### Data Issues

**Problem**: Audio loading fails

**Solution**: Convert to WAV format
```bash
# Install ffmpeg if needed
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```

---

**Problem**: Poor predictions

**Possible causes**:
1. Audio quality is poor
2. Text transcript is inaccurate
3. Domain mismatch (model trained on ESD, your data is different)
4. Wrong emotion labels expected

**Solutions**:
- Ensure audio is clear with minimal noise
- Use accurate transcripts
- Consider fine-tuning on your domain
- Check emotion label mapping

---

## 📚 Additional Resources

### Documentation
- **QUICK_START.md** - Quick commands and examples
- **USE_CHECKPOINT_GUIDE.md** - Comprehensive guide
- **example_usage.py** - Python code examples

### Related Files
- **scripts/eval.py** - Evaluation script
- **scripts/inference.py** - Inference script  
- **scripts/test_checkpoint.py** - Checkpoint verification
- **scripts/train.py** - Training script (if you want to retrain)

### External Resources
- [Official Paper](https://www.nature.com/articles/s41598-025-89202-x)
- [GitHub Repository](https://github.com/tpnam0901/MemoCMT)
- [HuBERT Paper](https://arxiv.org/abs/2106.07447)
- [BERT Paper](https://arxiv.org/abs/1810.04805)

---

## 💡 Pro Tips

1. **Best Checkpoint**: Use `best_acc/checkpoint_0.pth` for inference (best validation accuracy)

2. **Audio Quality**: Better audio quality = better predictions. Use clean recordings at 16kHz.

3. **Text Matters**: Even though text encoder is frozen, providing accurate transcripts helps the fusion module.

4. **Batch Processing**: For many files, use batch mode (much faster than one-by-one).

5. **Embeddings**: The model outputs embeddings (768-dim) which can be used for other tasks (clustering, retrieval, etc.).

6. **GPU**: Use GPU when available for 10-100x speedup over CPU.

---

## ✅ Checklist

- [ ] Activate conda environment: `conda activate MemoCMT`
- [ ] Test checkpoint: `python test_checkpoint.py`
- [ ] Run evaluation: `python eval.py -ckpt ...`
- [ ] Try single prediction: `python inference.py -ckpt ... -a ... -t ...`
- [ ] Try batch prediction: `python inference.py -ckpt ... -b ...`
- [ ] Review Python examples: `python example_usage.py`
- [ ] Read documentation: `QUICK_START.md` and `USE_CHECKPOINT_GUIDE.md`

---

## 🎉 You're Ready!

Your model is trained and ready to use. Start with the test checkpoint script to verify everything works, then try the evaluation and inference scripts.

For questions or issues, refer to:
1. QUICK_START.md (quick reference)
2. USE_CHECKPOINT_GUIDE.md (detailed guide)
3. example_usage.py (code examples)
4. This document (complete summary)

**Happy inferencing! 🎤🤖**

---

*Files created by Cursor AI Assistant to help you use your MemoCMT checkpoint*



