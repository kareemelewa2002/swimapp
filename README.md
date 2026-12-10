# Swim Race Video & Audio Telemetry Analyzer (`swimapp`)

A Python computer-vision and audio-signal pipeline that analyzes competitive swimming race footage from the starting beep to the wall touch, producing annotated race videos and structured JSON telemetry.

## Architecture & Pipeline

1. **Starting-Beep Audio Detection (`librosa`)**
   - Extracts the audio track from the race video and calibrates a baseline noise floor over the pre-start prefix window.
   - Detects the electronic starting horn/beep peak (`beep_time_s`, `beep_confidence`).
2. **Pose & Motion Tracking (`MediaPipe` + `OpenCV`)**
   - Tracks swimmer landmarks and body kinematics frame-by-frame to identify `first_movement_s`, `reaction_time_s`, and FINA false-start disqualifications (`is_dq` when `reaction_time_s < 0.10s` or negative).
   - Counts `arm_cycles` / `estimated_strokes` and computes average stroke tempo (`avg_tempo_spm`) and race duration (`race_duration_s`).
3. **Annotated Video & Telemetry Output**
   - Renders real-time HUD overlays onto the output `.mp4` video and writes structured race metrics to `analysis_status.json`.

## Sample Telemetry Output (`analysis_status.json`)

```json
{
  "profile": "25_free",
  "status": "success",
  "start_detected": true,
  "finish_detected": true,
  "beep_time_s": 4.46,
  "beep_confidence": 6.2,
  "first_movement_s": 4.33,
  "reaction_time_s": -0.125,
  "is_dq": true,
  "race_duration_s": 8.82,
  "arm_cycles": 12,
  "estimated_strokes": 12,
  "avg_tempo_spm": 108.8
}
```

## Setup & Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python demo_analyzer.py
```
