# MemoCMT Checkpoint Usage Guide

Your trained model is located at:
```
/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/
```

## Model Information
- **Model Type**: MemoCMT (Multimodal Emotion Recognition)
- **Text Encoder**: BERT (768-dim)
- **Audio Encoder**: HuBERT Base (768-dim)
- **Number of Classes**: 4 (Anger, Happiness, Sadness, Neutral)
- **Dataset**: ESD (Emotion Speech Dataset)

## Available Checkpoints
1. **Best Accuracy**: `weights/best_acc/checkpoint_0.pth` (recommended for inference)
2. **Best Loss**: `weights/best_loss/checkpoint_0.pth`
3. **Latest**: `weights/checkpoint_1000000.pth`

---

## Usage Options

### 1. Evaluate on Test Set

The easiest way to evaluate your model on the test dataset:

```bash
cd /projects/p32826/MemoCMT/scripts
python eval.py -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 -cm
```

**Arguments:**
- `-ckpt`: Path to checkpoint folder
- `-cm` or `--confusion_matrix`: Generate confusion matrix visualization
- `-l` or `--latest`: Use latest checkpoint instead of best_acc
- `-t` or `--test_set`: Specify test set file (default: test.pkl)

**Output:**
- Balanced Accuracy (BACC)
- Accuracy (ACC)  
- Macro F1 Score
- Weighted F1 Score
- Confusion Matrix (if -cm flag is used)

---

### 2. Batch Evaluation (Multiple Checkpoints)

To evaluate multiple checkpoints recursively:

```bash
cd /projects/p32826/MemoCMT/scripts
python eval.py -ckpt ../checkpoints/ESD -r
```

This will:
- Find all checkpoints in subdirectories
- Evaluate each one
- Save results to a CSV file

---

### 3. Inference on New Audio Files

Use the provided `inference.py` script to predict emotions from new audio files:

```bash
cd /projects/p32826/MemoCMT/scripts
python inference.py \
  --checkpoint ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  --audio_path /path/to/your/audio.wav \
  --text "The text transcript of the audio"
```

See `inference.py` for more details on batch processing and advanced usage.

---

### 4. Python API Usage

Load the model in your own Python scripts:

```python
import torch
import sys
sys.path.append('/projects/p32826/MemoCMT/src')

from configs.base import Config
from models import networks

# Load configuration
cfg = Config()
cfg.load('/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/cfg.log')

# Initialize model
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

# Now you can use the model for inference
# model(input_text, input_audio)
```

---

## Emotion Labels

The model predicts 4 emotions:
- **0**: Anger
- **1**: Happiness  
- **2**: Sadness
- **3**: Neutral

(Note: The exact mapping may depend on your preprocessing. Check `ESD_preprocessed/` for confirmation)

---

## Tips

1. **For best results**: Use the `best_acc` checkpoint
2. **Audio format**: The model expects 16kHz audio, max 128000 samples (~8 seconds)
3. **Text length**: Max 297 tokens for BERT
4. **Preprocessing**: Audio must be preprocessed the same way as during training
5. **Multimodal**: The model requires BOTH audio and text inputs

---

## Next Steps

1. Run evaluation on test set to verify model performance
2. Use inference script for predictions on new data
3. Fine-tune on your own dataset if needed
4. Export to ONNX for production deployment (see `export_onnx.py`)

---

## Troubleshooting

**Import errors**: Make sure you're in the correct conda environment:
```bash
conda activate MemoCMT
```

**CUDA out of memory**: Reduce batch size in config or use CPU:
```python
device = torch.device("cpu")
```

**Wrong predictions**: Ensure audio is preprocessed correctly and text transcripts are accurate

---

For more information, see the official paper: 
[MemoCMT: Cross-Modal Transformer-Based Multimodal Emotion Recognition System](https://www.nature.com/articles/s41598-025-89202-x)



