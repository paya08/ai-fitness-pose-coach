# AI Fitness Pose Coach

Real-time webcam workout tracker for squats and push-ups using MediaPipe Pose and OpenCV, with joint-angle calculation, rep counting, and live form feedback.

## Quick Start

1. Create and activate a virtual environment:
   - Git Bash: `python -m venv .venv && source .venv/Scripts/activate`
   - PowerShell: `python -m venv .venv && .\.venv\Scripts\Activate.ps1`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the app: `python fitness_pose_coach.py --exercise squat`

## Controls
- `1` — Switch to Squat mode
- `2` — Switch to Push-up mode
- `r` — Reset rep counter
- `q` — Quit

## Documentation
- Project report: `docs/pose_coach_report.docx`
