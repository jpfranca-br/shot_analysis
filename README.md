# Shooting Practice Video Analyzer (`shot_analysis`)

A web-based application designed for firearms practitioners to analyze training sessions. By combining **acoustic signature recognition** (`librosa`), **interactive waveform annotation** (`WaveSurfer.js`), and **automated transient detection**, the system identifies shot-timer beeps and gunshots within practice videos, computes precise draw and split times, and generates downloadable `.mp4` videos with burnt-in performance overlays (`opencv-python-headless`).

## TL;DR

- **What it is:** a web app that analyzes shooting practice videos. It finds the timer beep and each shot, computes draw, split and total times, and renders an `.mp4` with the times drawn on the video.
- **Install and run:**
  ```bash
  git clone https://github.com/jpfranca-br/shot_analysis.git && cd shot_analysis
  python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
  python -m pip install -r requirements.txt
  uvicorn backend.main:app --host 127.0.0.1 --port 8000
  ```
- **Use it:** open `http://127.0.0.1:8000`, pick a firearm and upload a video, or click **Load Sample**. The first time, mark the beep (<kbd>B</kbd>) and each shot (<kbd>S</kbd>). After that it detects them automatically.
- **Export:** click **Process Video with Burnt-In Overlays** and download the annotated video.

---

## Key Features

- **Unified Training & Automated Workflow**
  - **Default Firearms Included:** Pre-configured with **CZ P-10C 9mm**, **T4 5.56x45mm**, and **CBC 7022 .22LR**.
  - **Firearm & Signature Model Manager:** Built-in UI manager (`⚙ Manage Firearms & Signatures`) to add new firearms, rename or edit acoustic parameters (Beep Frequency Hz, Duration ms, Shot Decay Rate dB/s), reset a learned signature back to Cold Start, remove firearms, or restore defaults.
  - **Cold Start (Training Mode):** When a new firearm model is used for the first time, manually annotate the timer beep and gunshots on the interactive waveform to train its acoustic profile.
  - **Automated Detection Mode (Multimodal Video + Audio Supervised Model):** Once a profile exists for a firearm, future uploads automatically detect the timer beep ($t = 0.00\text{s}$) and gunshot timestamps using:
    - **Multimodal (Video + Audio) Feature Extraction (`backend/multimodal_detector.py`):** Combines the proven `cf032ba` 16-D acoustic vector (`13 MFCCs + spectral centroid + spectral bandwidth + spectral flatness`), narrowband spectral-crest beep detection, positive reverb step-up physics, and synchronized OpenCV visual recoil jerk, motion blur shock, and muzzle flash features.
    - **Slow Shots ($>2000\text{ ms}$) vs. Fast Shots ($\le 2000\text{ ms}$) Regime Physics & Templates:** Models slow/first shots ($>2000\text{ ms}$ apart) separately from fast follow-up shots ($\le 2000\text{ ms}$ apart riding on indoor reverberation tails).
    - **Multi-Video Positive + Hard-Negative Classifier & "Check Accuracy" Scorecard:** Each confirmed video harvests positive shots and hard negatives (reverb tails, range chatter, brass bounces) to train a per-firearm `scikit-learn` Random Forest classifier, and includes a **✔ Check Model Accuracy vs. Ground Truth** button to evaluate Precision, Recall, F1, and timing error (ms) across your test videos.
    - **Two-Beep (Start Beep + Time Limit / Par Time) Detection & Scoring Colors:** When a recording contains two timer beeps, the first beep is treated as the **Start Beep** ($t = 0.00\text{s}$, Amber) and the second beep as the **Time Limit Beep** (Purple). Shots occurring before or at the time limit (`✓ In Limit`) are highlighted in **Emerald Green**, while shots after the time limit (`⏰ Overtime`) are highlighted in **Orange-Red** across the waveform, splits table, live HUD, and burnt-in OpenCV rendered video.
  - **Continuous Profile Refinement:** Every time you confirm or adjust markers, the firearm's acoustic signature vector (`signatures.json`) is refined and versioned (`v1`, `v2`, ...).
- **Synchronized Video & 60fps Waveform Editor**
  - HTML5 video player locked in sync with an interactive **WaveSurfer.js v7** waveform and timeline ruler.
  - Variable playback speed (`0.5x`, `0.75x`, `1.0x`), timeline scrubbing, and waveform zoom slider.
  - Drag-and-drop markers and rapid keyboard shortcuts:
    - <kbd>B</kbd> — Set Start Timer Beep anchor at playhead ($t = 0.00\text{s}$)
    - <kbd>L</kbd> — Set 2nd Beep (Time Limit / Par Time) at playhead
    - <kbd>S</kbd> — Add Gunshot marker at playhead ($S_1, S_2, \dots, S_n$)
    - <kbd>Delete</kbd> / <kbd>Backspace</kbd> — Remove selected marker
    - <kbd>Space</kbd> — Play / Pause
- **Live Split & Stage Analytics**
  - **Draw / First Shot Time:** Elapsed time from Timer Beep to Shot 1 ($S_1 - t_{\text{beep}}$).
  - **Split Times:** Elapsed time between consecutive shots ($S_i - S_{i-1}$).
  - **Total Stage Time:** Cumulative time from Timer Beep to the final shot ($S_n - t_{\text{beep}}$).
- **Burnt-In OpenCV Video Overlay Rendering**
  - Renders a downloadable `.mp4` video with original audio preserved and high-contrast tactical HUD overlays showing the **Timer Beep indicator**, **Shot Number**, **Split Time**, **Total Elapsed Time**, and a cumulative **Shot Log**.
- **Built-In Sample Drill Generator**
  - Includes a one-click **Load Sample** button that synthesizes a range practice video with a 3000 Hz timer beep and 4 shots so you can test the entire workflow immediately.

---

## Project Structure

```text
shot_analysis/
├── backend/
│   ├── __init__.py
│   ├── main.py                # FastAPI application & REST endpoints (/api/upload, /api/annotations, /api/check)
│   ├── config.py              # Storage configuration loader (config.json & env vars)
│   ├── models.py              # Pydantic data schemas (FirearmAudioSignature, SessionCheckResult)
│   ├── storage.py             # Thread-safe local JSON store for signatures & sessions
│   ├── multimodal_detector.py # Multimodal (Video + Audio) beep/shot detector & per-firearm Random Forest trainer
│   ├── audio_engine.py        # Normalized mono PCM extraction & multimodal signature refinement
│   ├── analytics.py           # Draw time, split time, and stage time computation
│   ├── video_engine.py        # OpenCV burnt-in HUD overlay renderer & VFR-synced H.264/AAC remuxer
│   └── demo_generator.py      # Synthetic shooting practice video generator for instant testing
├── frontend/
│   ├── index.html          # Single-page application layout
│   ├── styles.css          # Tactical dark-mode stylesheet
│   └── app.js              # WaveSurfer.js v7 & video synchronization controller
├── tests/
│   └── test_app.py         # End-to-end automated pytest suite
├── functional_specification.md
├── config.json             # Storage configuration (default: do not store videos)
├── requirements.txt
├── pytest.ini
└── README.md
```

---

## Configuration (`config.json`)

By default, **uploaded and rendered videos are not permanently stored on the server** (`"store_videos": false`).
- Temporary media files for the active session are automatically deleted when a new video is uploaded, when the server starts or stops, or when `/api/cleanup` is called.
- Learned firearm acoustic signatures (`data/signatures.json`) are always preserved.

You can customize this behavior in [`config.json`](./config.json):

```json
{
  "store_videos": false,
  "store_uploaded_videos": false,
  "store_rendered_videos": false
}
```

- Set `"store_videos": true` to keep both uploaded and rendered videos on the server (`data/uploads/` and `data/outputs/`).
- Or toggle `"store_uploaded_videos"` and `"store_rendered_videos"` individually.
- You can also override this at runtime with the environment variable `ANALYZER_STORE_VIDEOS=true`.

---

## Prerequisites

- **Python 3.10+** (Python 3.11 or 3.12 recommended)
- **Git** (to clone the repository)
- **Modern Web Browser** (Chrome, Edge, Firefox, or Safari)

> **Note:** You do **not** need to install FFmpeg separately. The `imageio-ffmpeg` package listed in `requirements.txt` automatically bundles a self-contained FFmpeg binary for audio extraction and video remuxing.

---

## How to Download & Install

### 1. Clone the Repository

Open your terminal (PowerShell, Command Prompt, macOS Terminal, or Linux shell) and run:

```bash
git clone https://github.com/jpfranca-br/shot_analysis.git
cd shot_analysis
```

*(Alternatively, click **Code → Download ZIP** on GitHub, extract the archive, and open a terminal inside the extracted folder.)*

### 2. Create & Activate a Virtual Environment

> **Tip:** Using `--clear` ensures any previous virtual environment files (e.g., from a different Python version) are cleanly replaced.

**On Windows (PowerShell):**
```powershell
python -m venv --clear .venv
.\.venv\Scripts\Activate.ps1
```

**On Windows (Command Prompt):**
```cmd
python -m venv --clear .venv
.venv\Scripts\activate.bat
```

**On macOS / Linux:**
```bash
python3 -m venv --clear .venv
source .venv/bin/activate
```

### 3. Install Dependencies

Upgrade `pip` and install the required packages from `requirements.txt`:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Running the Application

Start the FastAPI server with `uvicorn`:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Once the server starts, open your browser and navigate to:

```text
http://127.0.0.1:8000
```

---

## Quick Start Usage Guide

1. **Select or Manage a Firearm Model:**
   - Choose a preset (`CZ P-10C 9mm`, `T4 5.56x45mm`, `CBC 7022 .22LR`), choose `+ Custom Firearm Name...`, or click **⚙ Manage Firearms & Signatures** to add, rename, edit, reset, or remove firearm models.
2. **Upload a Video (or Load Sample):**
   - Drag and drop a `.mp4`, `.mov`, or `.webm` shooting video and click **Analyze**, **OR** click **Load Sample** to generate a ready-to-use practice video.
3. **Review or Annotate Markers:**
   - **Cold Start:** Scrub or play the video (`0.5x`–`1.0x`), press <kbd>B</kbd> (or click **+ Set Beep**) at the start timer beep, optionally press <kbd>L</kbd> (or click **+ Time Limit**) at a second time-limit beep, and press <kbd>S</kbd> (or click **+ Add Shot**) at each gunshot peak.
   - **Automated Mode:** Review the automatically placed markers and drag any marker on the waveform to fine-tune its timestamp.
4. **Refine Profile & Render Video:**
   - Click **Confirm Markers & Refine Audio Profile** to save/update the acoustic signature for that firearm.
   - Click **⚙ Process Video with Burnt-In Overlays** to generate the annotated MP4 video, preview it directly in the browser, or click **⬇ Download Annotated Video (.MP4)**.

---

## Running Automated Tests

To run the automated test suite covering upload validation, mono PCM extraction, acoustic profile learning, automated `librosa` detection, split calculation, and OpenCV video rendering:

```bash
pytest -v
```
