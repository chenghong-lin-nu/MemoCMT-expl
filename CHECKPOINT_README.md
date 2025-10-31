# 🎯 How to Use Your Trained MemoCMT Checkpoint

Congratulations! Your MemoCMT model has been trained successfully.

**Checkpoint**: `/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/`

---

## 📖 Start Here

I've created comprehensive documentation and tools to help you use your checkpoint:

### 1. **QUICK_START.md** ⭐ - Read This First!
Quick commands to get started immediately.

```bash
cat /projects/p32826/MemoCMT/QUICK_START.md
```

### 2. **CHECKPOINT_SUMMARY.md** - Complete Overview
Everything about your model: architecture, training details, use cases, and troubleshooting.

```bash
cat /projects/p32826/MemoCMT/CHECKPOINT_SUMMARY.md
```

### 3. **USE_CHECKPOINT_GUIDE.md** - Detailed Guide
In-depth documentation for all features.

```bash
cat /projects/p32826/MemoCMT/USE_CHECKPOINT_GUIDE.md
```

---

## 🚀 Quick Commands

### Test Your Checkpoint
```bash
conda activate MemoCMT
cd /projects/p32826/MemoCMT/scripts
python test_checkpoint.py
```

### Evaluate on Test Set
```bash
python eval.py -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 -cm
```

### Single Audio Prediction
```bash
python inference.py \
  -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  -a /path/to/audio.wav \
  -t "text transcript" \
  -p
```

### Batch Processing
```bash
python inference.py \
  -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  -b your_data.csv \
  -p
```

### Helper Script
```bash
cd /projects/p32826/MemoCMT
./run_inference.sh test              # Test checkpoint
./run_inference.sh eval              # Evaluate
./run_inference.sh predict audio.wav "text"  # Predict
./run_inference.sh batch data.csv    # Batch
```

---

## 📁 New Files Created

### Documentation (Start Here)
- ✅ **QUICK_START.md** - Quick reference guide
- ✅ **CHECKPOINT_SUMMARY.md** - Complete overview
- ✅ **USE_CHECKPOINT_GUIDE.md** - Detailed documentation
- ✅ **CHECKPOINT_README.md** - This file (index)

### Scripts (Tools to Use)
- ✅ **scripts/inference.py** - Main inference script
- ✅ **scripts/test_checkpoint.py** - Verify checkpoint
- ✅ **run_inference.sh** - Convenient wrapper script

### Examples (Learn from These)
- ✅ **example_usage.py** - Python code examples
- ✅ **batch_template.csv** - CSV template for batch processing

---

## 🎯 What Can You Do?

### ✅ Evaluate Model Performance
See how well your model performs on the test dataset:
```bash
cd scripts && python eval.py -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 -cm
```

### ✅ Predict Emotions from Audio
Get emotion predictions from new audio files:
```bash
cd scripts && python inference.py -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  -a audio.wav -t "transcript" -p
```

### ✅ Batch Process Multiple Files
Process many audio files at once:
```bash
cd scripts && python inference.py -ckpt ../checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424 \
  -b data.csv -p
```

### ✅ Use in Your Python Code
Integrate into your own applications:
```python
from inference import MemoCMTInference

model = MemoCMTInference(checkpoint_path='...')
result = model.predict(audio_path='audio.wav', text='transcript')
print(f"Emotion: {result['emotion']} ({result['confidence']:.2%})")
```

---

## 📊 Your Model Details

| Property | Value |
|----------|-------|
| **Model Type** | MemoCMT (Cross-Modal Transformer) |
| **Text Encoder** | BERT (768-dim) |
| **Audio Encoder** | HuBERT Base (768-dim) |
| **Emotions** | Anger, Happiness, Sadness, Neutral |
| **Dataset** | ESD (Emotion Speech Dataset) |
| **Best Checkpoint** | `weights/best_acc/checkpoint_0.pth` |

---

## 🔍 File Structure

```
/projects/p32826/MemoCMT/
│
├── 📖 Documentation (Read These)
│   ├── QUICK_START.md              ⭐ Start here!
│   ├── CHECKPOINT_SUMMARY.md       📊 Complete overview
│   ├── USE_CHECKPOINT_GUIDE.md     📚 Detailed guide
│   └── CHECKPOINT_README.md        📋 This file
│
├── 🛠️ Tools (Use These)
│   ├── scripts/
│   │   ├── inference.py            🎤 Main inference script
│   │   ├── test_checkpoint.py      ✅ Verify checkpoint
│   │   └── eval.py                 📊 Evaluate model
│   └── run_inference.sh            🚀 Convenient wrapper
│
├── 💡 Examples (Learn from These)
│   ├── example_usage.py            💻 Python examples
│   └── batch_template.csv          📄 CSV template
│
└── 💾 Your Model
    └── checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/
        ├── cfg.log                 ⚙️ Configuration
        └── weights/
            └── best_acc/
                └── checkpoint_0.pth 🎯 Your trained model!
```

---

## 🎓 Learning Path

### Beginner
1. Read **QUICK_START.md**
2. Run `test_checkpoint.py` to verify everything works
3. Try single prediction with `inference.py`
4. Review `example_usage.py`

### Intermediate
1. Run evaluation with `eval.py` to see model performance
2. Process multiple files with batch mode
3. Explore Python API in your own scripts
4. Customize inference parameters

### Advanced
1. Read **USE_CHECKPOINT_GUIDE.md** for all features
2. Access model embeddings for downstream tasks
3. Fine-tune on your own dataset
4. Export to ONNX for production deployment

---

## 🆘 Need Help?

### Quick Fixes

**"Module not found"** → Install dependencies:
```bash
conda activate MemoCMT
pip install -r requirements.txt
```

**"Checkpoint not found"** → Check path:
```bash
ls -la /projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/weights/best_acc/
```

**"CUDA out of memory"** → Use CPU:
```bash
python inference.py ... --device cpu
```

### Documentation

- See **CHECKPOINT_SUMMARY.md** for complete troubleshooting guide
- Check **USE_CHECKPOINT_GUIDE.md** for detailed explanations
- Review **example_usage.py** for code examples

---

## 🎉 You're All Set!

Your MemoCMT model is ready to predict emotions from audio and text!

**Next Steps:**
1. ⭐ Read QUICK_START.md
2. ✅ Test your checkpoint
3. 🎤 Run your first prediction
4. 📊 Evaluate on test set

---

## 📚 External Resources

- [MemoCMT Paper (Nature)](https://www.nature.com/articles/s41598-025-89202-x)
- [GitHub Repository](https://github.com/tpnam0901/MemoCMT)

---

**Questions?** All documentation is in this directory! Start with **QUICK_START.md** 🚀

*Created by Cursor AI Assistant to help you use your trained MemoCMT model*



