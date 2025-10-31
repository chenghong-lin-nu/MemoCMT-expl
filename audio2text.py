""" [clj8621] 2025-10-30
This file is used to transcribe audio files into text using the Whisper model.
The output is saved in the transcripts_output directory.
The output is saved in the following format:
- {audio_name}_full.txt: the full transcription
- {audio_name}_timestamped.json: the timestamped transcription
- {audio_name}_full_result.json: the complete data
"""

import whisper
import os
import json
from pathlib import Path

# Create output directory
output_dir = Path("/projects/p32826/MemoCMT/transcripts_output")
output_dir.mkdir(parents=True, exist_ok=True)

# Load model and transcribe
model = whisper.load_model("turbo")
audio_file = "/projects/p32826/video_data/output_audio2.wav"
result = model.transcribe(audio_file)

# Get base filename
audio_name = Path(audio_file).stem

# Print full text
print("Full transcription:")
print(result["text"])
print("\n" + "="*50 + "\n")

# Print segments with timestamps
print("Segments with timestamps:")
for segment in result["segments"]:
    start = segment["start"]
    end = segment["end"]
    text = segment["text"]
    print(f"[{start:.2f}s -> {end:.2f}s] {text}")

# Save full transcription (plain text)
with open(output_dir / f"{audio_name}_full.txt", "w", encoding="utf-8") as f:
    f.write(result["text"])

# Save timestamped transcription as JSON
timestamped_segments = []
for segment in result["segments"]:
    timestamped_segments.append({
        "start": segment["start"],
        "end": segment["end"],
        "text": segment["text"]
    })

with open(output_dir / f"{audio_name}_timestamped.json", "w", encoding="utf-8") as f:
    json.dump(timestamped_segments, f, indent=2, ensure_ascii=False)

# Save full result as JSON
with open(output_dir / f"{audio_name}_full_result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

print(f"\n✓ Transcription saved to: {output_dir}")
print(f"  - {audio_name}_full.txt (plain text)")
print(f"  - {audio_name}_timestamped.json (timestamped segments as JSON)")
print(f"  - {audio_name}_full_result.json (complete data)")
