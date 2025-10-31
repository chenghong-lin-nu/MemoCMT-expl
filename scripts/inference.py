"""
Inference script for MemoCMT model
Predict emotions from audio files with text transcripts
"""

import logging
import os
import sys
import argparse
import torch
import torchaudio
import numpy as np
from typing import List, Tuple, Dict

# Add src to path
lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

from configs.base import Config
from models import networks
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Emotion labels for ESD dataset
EMOTION_LABELS = {
    0: "Anger",
    1: "Happiness", 
    2: "Sadness",
    3: "Neutral",
}


class MemoCMTInference:
    """Wrapper class for MemoCMT model inference"""
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = None,
        use_best_acc: bool = True,
    ):
        """
        Initialize the inference model
        
        Args:
            checkpoint_path: Path to checkpoint folder or .pth file
            device: Device to use (cuda/cpu), auto-detect if None
            use_best_acc: Use best_acc checkpoint if True, else use best_loss
        """
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        logging.info(f"Using device: {self.device}")
        
        # Load configuration
        if os.path.isdir(checkpoint_path):
            cfg_path = os.path.join(checkpoint_path, "cfg.log")
            if use_best_acc:
                weight_path = os.path.join(checkpoint_path, "weights/best_acc/checkpoint_0.pth")
            else:
                weight_path = os.path.join(checkpoint_path, "weights/best_loss/checkpoint_0.pth")
        else:
            # Direct path to .pth file
            weight_path = checkpoint_path
            cfg_path = os.path.join(os.path.dirname(os.path.dirname(checkpoint_path)), "cfg.log")
            
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        if not os.path.exists(weight_path):
            raise FileNotFoundError(f"Weight file not found: {weight_path}")
            
        logging.info(f"Loading config from: {cfg_path}")
        logging.info(f"Loading weights from: {weight_path}")
        
        # Load config
        self.cfg = Config()
        self.cfg.load(cfg_path)
        
        # Initialize model
        self.model = getattr(networks, self.cfg.model_type)(self.cfg)
        self.model.to(self.device)
        
        # Load weights
        checkpoint = torch.load(weight_path, map_location=self.device)
        if "state_dict_network" in checkpoint:
            self.model.load_state_dict(checkpoint["state_dict_network"])
        else:
            self.model.load_state_dict(checkpoint)
            
        self.model.eval()
        
        # Initialize tokenizer
        if self.cfg.text_encoder_type == "bert":
            tokenizer_name = "bert-base-uncased"
        elif self.cfg.text_encoder_type == "roberta":
            tokenizer_name = "roberta-base"
        else:
            tokenizer_name = "bert-base-uncased"
            
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        logging.info("Model loaded successfully!")
        logging.info(f"Model type: {self.cfg.model_type}")
        logging.info(f"Text encoder: {self.cfg.text_encoder_type}")
        logging.info(f"Audio encoder: {self.cfg.audio_encoder_type}")
        
    def preprocess_audio(self, audio_path: str) -> torch.Tensor:
        """
        Load and preprocess audio file
        
        Args:
            audio_path: Path to audio file (.wav, .mp3, etc.)
            
        Returns:
            Preprocessed audio tensor
        """
        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            
        # Flatten to 1D
        waveform = waveform.squeeze(0)
        
        # Truncate or pad to max_length
        max_length = self.cfg.audio_max_length
        if len(waveform) > max_length:
            waveform = waveform[:max_length]
        elif len(waveform) < max_length:
            waveform = torch.nn.functional.pad(
                waveform, (0, max_length - len(waveform))
            )
            
        return waveform
    
    def preprocess_text(self, text: str) -> torch.Tensor:
        """
        Tokenize text input
        
        Args:
            text: Text transcript
            
        Returns:
            Tokenized input_ids tensor
        """
        encoding = self.tokenizer(
            text,
            max_length=self.cfg.text_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return encoding["input_ids"]
    
    def predict(
        self,
        audio_path: str,
        text: str,
        return_probs: bool = False,
    ) -> Dict:
        """
        Predict emotion from audio and text
        
        Args:
            audio_path: Path to audio file
            text: Text transcript
            return_probs: Return probability distribution if True
            
        Returns:
            Dictionary with prediction results
        """
        # Preprocess inputs
        audio = self.preprocess_audio(audio_path)
        input_ids = self.preprocess_text(text)
        
        # Add batch dimension and move to device
        audio = audio.unsqueeze(0).to(self.device)
        input_ids = input_ids.to(self.device)
        
        # Inference
        with torch.no_grad():
            output = self.model(input_ids, audio)[0]
            probs = torch.nn.functional.softmax(output, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_idx].item()
            
        result = {
            "emotion": EMOTION_LABELS.get(pred_idx, f"Unknown-{pred_idx}"),
            "emotion_id": pred_idx,
            "confidence": confidence,
        }
        
        if return_probs:
            result["probabilities"] = {
                EMOTION_LABELS[i]: probs[0, i].item()
                for i in range(len(EMOTION_LABELS))
            }
            
        return result
    
    def predict_batch(
        self,
        audio_paths: List[str],
        texts: List[str],
        return_probs: bool = False,
    ) -> List[Dict]:
        """
        Predict emotions for multiple audio-text pairs
        
        Args:
            audio_paths: List of audio file paths
            texts: List of text transcripts
            return_probs: Return probability distributions if True
            
        Returns:
            List of prediction result dictionaries
        """
        if len(audio_paths) != len(texts):
            raise ValueError("Number of audio files and texts must match")
            
        results = []
        for audio_path, text in zip(audio_paths, texts):
            result = self.predict(audio_path, text, return_probs)
            result["audio_path"] = audio_path
            results.append(result)
            
        return results


def main():
    parser = argparse.ArgumentParser(
        description="MemoCMT Inference - Predict emotions from audio and text"
    )
    parser.add_argument(
        "-ckpt",
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint folder or .pth file",
    )
    parser.add_argument(
        "-a",
        "--audio_path",
        type=str,
        default=None,
        help="Path to single audio file",
    )
    parser.add_argument(
        "-t",
        "--text",
        type=str,
        default=None,
        help="Text transcript for the audio",
    )
    parser.add_argument(
        "-b",
        "--batch_file",
        type=str,
        default=None,
        help="Path to CSV/TSV file with audio_path,text columns for batch processing",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use (auto-detect if not specified)",
    )
    parser.add_argument(
        "-p",
        "--probs",
        action="store_true",
        help="Show probability distribution for all emotions",
    )
    parser.add_argument(
        "--use_best_loss",
        action="store_true",
        help="Use best_loss checkpoint instead of best_acc",
    )
    
    args = parser.parse_args()
    
    # Initialize model
    model = MemoCMTInference(
        checkpoint_path=args.checkpoint,
        device=args.device,
        use_best_acc=not args.use_best_loss,
    )
    
    # Single file prediction
    if args.audio_path and args.text:
        logging.info(f"Processing: {args.audio_path}")
        result = model.predict(args.audio_path, args.text, return_probs=args.probs)
        
        print("\n" + "="*60)
        print("PREDICTION RESULT")
        print("="*60)
        print(f"Audio: {args.audio_path}")
        print(f"Text: {args.text}")
        print(f"\nPredicted Emotion: {result['emotion']}")
        print(f"Confidence: {result['confidence']:.2%}")
        
        if args.probs:
            print("\nProbability Distribution:")
            for emotion, prob in result["probabilities"].items():
                print(f"  {emotion:12s}: {prob:.2%}")
        print("="*60 + "\n")
        
    # Batch prediction from file
    elif args.batch_file:
        import pandas as pd
        
        logging.info(f"Loading batch file: {args.batch_file}")
        
        # Detect delimiter
        delimiter = "\t" if args.batch_file.endswith(".tsv") else ","
        df = pd.read_csv(args.batch_file, delimiter=delimiter)
        
        if "audio_path" not in df.columns or "text" not in df.columns:
            raise ValueError("Batch file must have 'audio_path' and 'text' columns")
            
        audio_paths = df["audio_path"].tolist()
        texts = df["text"].tolist()
        
        logging.info(f"Processing {len(audio_paths)} audio files...")
        results = model.predict_batch(audio_paths, texts, return_probs=args.probs)
        
        # Add results to dataframe
        df["predicted_emotion"] = [r["emotion"] for r in results]
        df["confidence"] = [r["confidence"] for r in results]
        
        if args.probs:
            for emotion in EMOTION_LABELS.values():
                df[f"prob_{emotion.lower()}"] = [
                    r["probabilities"][emotion] for r in results
                ]
        
        # Save results
        output_file = args.batch_file.replace(".csv", "_predictions.csv").replace(".tsv", "_predictions.tsv")
        df.to_csv(output_file, index=False, sep=delimiter)
        logging.info(f"Results saved to: {output_file}")
        
        # Print summary
        print("\n" + "="*60)
        print("BATCH PREDICTION SUMMARY")
        print("="*60)
        print(f"Total files processed: {len(results)}")
        print("\nEmotion Distribution:")
        emotion_counts = df["predicted_emotion"].value_counts()
        for emotion, count in emotion_counts.items():
            print(f"  {emotion:12s}: {count:3d} ({count/len(results)*100:.1f}%)")
        print(f"\nResults saved to: {output_file}")
        print("="*60 + "\n")
        
    else:
        parser.print_help()
        print("\nError: Must provide either:")
        print("  1. --audio_path and --text for single file prediction")
        print("  2. --batch_file for batch processing")
        sys.exit(1)


if __name__ == "__main__":
    main()



