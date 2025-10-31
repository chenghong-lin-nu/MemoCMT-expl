import whisperx
import gc
from whisperx.diarize import DiarizationPipeline
import json
from pathlib import Path

device = "cuda"  # or "cuda"
audio_file = "/projects/p32826/video_data/output_audio3.wav"
audio_name = Path(audio_file).stem

output_dir = Path("/projects/p32826/MemoCMT/transcripts_output")
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Transcribe with Whisper
model = whisperx.load_model("large-v3", device)
audio = whisperx.load_audio(audio_file)
result = model.transcribe(audio)
print(result['segments'])

# # 2. Align timestamps
model_a, metadata = whisperx.load_align_model(language_code="en", device=device)
result = whisperx.align(result["segments"], model_a, metadata, audio_file, device)
print('After alignment:', result['segments'])

# # 3. Assign speakers
diarize_model = DiarizationPipeline(use_auth_token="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", device=device)
diarize_segments = diarize_model(audio_file)
result = whisperx.assign_word_speakers(diarize_segments, result)

speakers_result = []
# # Output with speakers
for segment in result["segments"]:
    # Get speaker from segment, or try to infer from words, or use UNKNOWN
    speaker = segment.get('speaker', None)
    
    # If no speaker at segment level, try to get most common speaker from words
    if speaker is None and 'words' in segment:
        word_speakers = [w.get('speaker') for w in segment['words'] if w.get('speaker')]
        if word_speakers:
            # Use the most common speaker in the segment
            speaker = max(set(word_speakers), key=word_speakers.count)
        else:
            speaker = 'UNKNOWN'
    elif speaker is None:
        speaker = 'UNKNOWN'
    
    print(f"Speaker {speaker} [{segment['start']:.1f}s]: {segment['text']}")
    speakers_result.append({
        "speaker": speaker,
        "start": segment['start'],
        "end": segment['end'],
        "text": segment['text']
    })

# write the result to a json file
with open(output_dir / f"{audio_name}_speaker_result.json", "w", encoding="utf-8") as f:
    json.dump(speakers_result, f, indent=2, ensure_ascii=False)