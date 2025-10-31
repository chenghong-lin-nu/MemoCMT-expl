"""
Example usage of MemoCMT model for inference
This demonstrates how to load and use your trained checkpoint in Python code
"""

import torch
import sys
import os

# Add src to path
sys.path.append('/projects/p32826/MemoCMT/src')

from configs.base import Config
from models import networks
from transformers import AutoTokenizer
import torchaudio

# =============================================================================
# EXAMPLE 1: Quick Inference
# =============================================================================

def example_quick_inference():
    """Load model and make a single prediction"""
    
    print("\n" + "="*70)
    print("EXAMPLE 1: Quick Inference")
    print("="*70)
    
    # 1. Load configuration
    cfg = Config()
    cfg.load('/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/cfg.log')
    
    # 2. Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = getattr(networks, cfg.model_type)(cfg)
    model.to(device)
    
    # 3. Load checkpoint
    checkpoint_path = '/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/weights/best_acc/checkpoint_0.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict_network'])
    model.eval()
    
    print("✓ Model loaded successfully!")
    print(f"  Model type: {cfg.model_type}")
    print(f"  Text encoder: {cfg.text_encoder_type}")
    print(f"  Audio encoder: {cfg.audio_encoder_type}")
    print(f"  Number of classes: {cfg.num_classes}")
    
    # 4. Prepare dummy input (replace with your actual data)
    # Text input
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    text = "I am so happy today!"
    input_ids = tokenizer(
        text,
        max_length=cfg.text_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )["input_ids"].to(device)
    
    # Audio input (dummy example - replace with actual audio loading)
    audio = torch.randn(1, cfg.audio_max_length).to(device)  # [batch, samples]
    
    # 5. Make prediction
    with torch.no_grad():
        output = model(input_ids, audio)[0]
        probs = torch.nn.functional.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()
    
    emotions = {0: "Anger", 1: "Happiness", 2: "Sadness", 3: "Neutral"}
    
    print(f"\n✓ Prediction complete!")
    print(f"  Text: '{text}'")
    print(f"  Predicted emotion: {emotions[pred_class]}")
    print(f"  Confidence: {confidence:.2%}")
    print(f"  Probabilities: {dict(zip(emotions.values(), [f'{p:.2%}' for p in probs[0].cpu().numpy()]))}")


# =============================================================================
# EXAMPLE 2: Load Real Audio File
# =============================================================================

def example_load_audio_file(audio_path: str, text: str):
    """Load model and predict from a real audio file"""
    
    print("\n" + "="*70)
    print("EXAMPLE 2: Real Audio File Inference")
    print("="*70)
    
    # Check if audio file exists
    if not os.path.exists(audio_path):
        print(f"⚠ Audio file not found: {audio_path}")
        print("  Please provide a valid audio file path")
        return
    
    # 1. Load model (same as Example 1)
    cfg = Config()
    cfg.load('/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/cfg.log')
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = getattr(networks, cfg.model_type)(cfg)
    model.to(device)
    
    checkpoint_path = '/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424/weights/best_acc/checkpoint_0.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict_network'])
    model.eval()
    
    # 2. Load and preprocess audio
    waveform, sample_rate = torchaudio.load(audio_path)
    
    # Convert to mono if stereo
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # Resample to 16kHz if needed
    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        waveform = resampler(waveform)
    
    # Flatten and pad/truncate
    waveform = waveform.squeeze(0)
    max_length = cfg.audio_max_length
    if len(waveform) > max_length:
        waveform = waveform[:max_length]
    elif len(waveform) < max_length:
        waveform = torch.nn.functional.pad(waveform, (0, max_length - len(waveform)))
    
    audio = waveform.unsqueeze(0).to(device)  # Add batch dimension
    
    # 3. Tokenize text
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    input_ids = tokenizer(
        text,
        max_length=cfg.text_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )["input_ids"].to(device)
    
    # 4. Make prediction
    with torch.no_grad():
        output = model(input_ids, audio)[0]
        probs = torch.nn.functional.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()
    
    emotions = {0: "Anger", 1: "Happiness", 2: "Sadness", 3: "Neutral"}
    
    print(f"✓ Prediction complete!")
    print(f"  Audio file: {audio_path}")
    print(f"  Text: '{text}'")
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Audio duration: {len(waveform) / 16000:.2f} seconds")
    print(f"\n  Predicted emotion: {emotions[pred_class]}")
    print(f"  Confidence: {confidence:.2%}")
    print(f"\n  All probabilities:")
    for emotion, prob in zip(emotions.values(), probs[0].cpu().numpy()):
        print(f"    {emotion:12s}: {prob:.2%}")


# =============================================================================
# EXAMPLE 3: Use the Inference Class (Easiest)
# =============================================================================

def example_use_inference_class():
    """Use the provided inference wrapper class"""
    
    print("\n" + "="*70)
    print("EXAMPLE 3: Using Inference Class (Recommended)")
    print("="*70)
    
    # This is the easiest way!
    sys.path.append('/projects/p32826/MemoCMT/scripts')
    from inference import MemoCMTInference
    
    # 1. Initialize model
    model = MemoCMTInference(
        checkpoint_path='/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424',
        use_best_acc=True,
    )
    
    print("✓ Model loaded successfully!\n")
    
    # 2. Make prediction (if you have an audio file)
    # Uncomment and modify the following lines:
    
    # result = model.predict(
    #     audio_path='/path/to/your/audio.wav',
    #     text='Your text transcript here',
    #     return_probs=True,
    # )
    # 
    # print(f"Predicted Emotion: {result['emotion']}")
    # print(f"Confidence: {result['confidence']:.2%}")
    # print("\nAll probabilities:")
    # for emotion, prob in result['probabilities'].items():
    #     print(f"  {emotion:12s}: {prob:.2%}")
    
    print("To use this method:")
    print("  1. Uncomment the lines above")
    print("  2. Replace the audio_path and text with your data")
    print("  3. Run this script again")


# =============================================================================
# EXAMPLE 4: Batch Processing
# =============================================================================

def example_batch_processing(audio_files: list, texts: list):
    """Process multiple audio files at once"""
    
    print("\n" + "="*70)
    print("EXAMPLE 4: Batch Processing")
    print("="*70)
    
    if len(audio_files) != len(texts):
        print("⚠ Number of audio files and texts must match!")
        return
    
    sys.path.append('/projects/p32826/MemoCMT/scripts')
    from inference import MemoCMTInference
    
    # Initialize model
    model = MemoCMTInference(
        checkpoint_path='/projects/p32826/MemoCMT/checkpoints/ESD/MemoCMT_bert_hubert_base/20251026-233424',
    )
    
    # Process all files
    results = model.predict_batch(audio_files, texts, return_probs=True)
    
    # Print results
    print(f"✓ Processed {len(results)} files\n")
    for i, result in enumerate(results):
        print(f"File {i+1}: {os.path.basename(result['audio_path'])}")
        print(f"  Text: {texts[i][:50]}...")
        print(f"  Emotion: {result['emotion']} ({result['confidence']:.2%})")
        print()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print(" MemoCMT Model - Usage Examples")
    print("="*70)
    print("\nThis script demonstrates different ways to use your trained model.")
    print("Choose which example to run:\n")
    
    # Example 1: Quick inference with dummy data
    example_quick_inference()
    
    # Example 2: Load real audio file
    # Modify the path to your actual audio file
    example_audio_path = "/projects/p32826/MemoCMT/data/Emotion_Speech_Dataset/0001/Happy/0001_000351.wav"
    example_text = "I am so happy today"
    
    if os.path.exists(example_audio_path):
        example_load_audio_file(example_audio_path, example_text)
    else:
        print("\n" + "="*70)
        print("EXAMPLE 2: Skipped (no audio file found)")
        print("="*70)
        print(f"To run Example 2, provide a valid audio file path")
        print(f"Searched for: {example_audio_path}")
    
    # Example 3: Use inference class
    example_use_inference_class()
    
    # Example 4: Batch processing
    # Uncomment and modify if you have multiple files:
    # example_audio_files = ["/path/to/audio1.wav", "/path/to/audio2.wav"]
    # example_texts = ["Text for audio 1", "Text for audio 2"]
    # example_batch_processing(example_audio_files, example_texts)
    
    print("\n" + "="*70)
    print(" Examples Complete!")
    print("="*70)
    print("\nFor more details, see:")
    print("  - USE_CHECKPOINT_GUIDE.md")
    print("  - scripts/inference.py")
    print("  - scripts/eval.py")
    print("="*70 + "\n")



