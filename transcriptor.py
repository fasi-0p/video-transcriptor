# -------------------------------------------------------------
# Timestamped Transcript Generator (Jupyter Notebook Version)
# -------------------------------------------------------------
# Requirements:
#   pip install openai-whisper torch
#   ffmpeg must be installed on the system
#
# Input:
#   videos/*.mp4   (folder must exist)
#
# Output:
#   transcripts/*.txt
#
# Each line format:
#   start --> end  text
#
# -------------------------------------------------------------

import os
import glob
import subprocess
import whisper
import torch

# ---------------------------
# Helper functions
# ---------------------------

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def extract_audio(video_path, audio_path):
    """Extract .wav audio from a video using ffmpeg."""
    try:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            audio_path
        ]
        subprocess.run(cmd, check=True)
    except Exception as e:
        print(f"    [ERROR] ffmpeg extraction failed: {e}")
        return False

    if not os.path.exists(audio_path) or os.path.getsize(audio_path) < 200:
        print("    [WARN] Audio missing or too small. Skipping.")
        return False

    return True

def transcribe_audio(audio_path, model):
    """Run Whisper and return segments."""
    try:
        result = model.transcribe(audio_path, verbose=False)
        return result.get("segments", [])
    except Exception as e:
        print(f"    [ERROR] Transcription failed: {e}")
        return None

def format_timestamps(segments, precision=1):
    """Convert Whisper segments to: start --> end  text"""
    lines = []
    for seg in segments:
        start = round(seg["start"], precision)
        end = round(seg["end"], precision)
        text = seg["text"].strip()
        if text:
            lines.append(f"{start:.1f} --> {end:.1f}  {text}")
    return lines

def save_transcript(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

# ---------------------------
# Main pipeline
# ---------------------------

videos_dir = r"C:\Users\FASI OWAIZ AHMED\Desktop\transcriptor\videos"
out_dir = r"C:\Users\FASI OWAIZ AHMED\Desktop\transcriptor\transcripts"
tmp_audio_dir = r"C:\Users\FASI OWAIZ AHMED\Desktop\transcriptor\temp_audio"

ensure_dir(videos_dir)
ensure_dir(out_dir)
ensure_dir(tmp_audio_dir)

# Load Whisper model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = whisper.load_model("small", device=device)

video_files = sorted(glob.glob(os.path.join(videos_dir, "*.mp4")))

print(f"[INFO] Found {len(video_files)} video(s).")

for i, video_path in enumerate(video_files, 1):
    name = os.path.splitext(os.path.basename(video_path))[0]
    print(f"\n[{i}/{len(video_files)}] Processing: {name}.mp4")

    audio_path = os.path.join(tmp_audio_dir, f"{name}.wav")
    txt_path = os.path.join(out_dir, f"{name}.txt")

    # 1. Extract audio
    ok = extract_audio(video_path, audio_path)
    if not ok:
        print("    [SKIP] Could not extract audio.")
        continue

    # 2. Transcribe
    segments = transcribe_audio(audio_path, model)
    if not segments:
        print("    [SKIP] No segments returned.")
        continue

    # 3. Format lines
    lines = format_timestamps(segments)
    if not lines:
        print("    [SKIP] Empty transcript.")
        continue

    # 4. Save transcript
    save_transcript(txt_path, lines)
    print(f"    [OK] Saved transcript → {txt_path}")

    # 5. Cleanup audio
    try:
        os.remove(audio_path)
    except:
        pass

print("\n[DONE] All transcripts generated.")
