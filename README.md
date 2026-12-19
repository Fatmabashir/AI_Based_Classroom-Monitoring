# AI-Based Classroom Monitoring System

## Overview

An AI-powered, real-time multimodal classroom monitoring system that combines computer vision, speech recognition, natural language processing, and generative AI to analyze classroom activities, student behavior, and lecture content through an interactive dashboard.

The system integrates visual and audio monitoring into a unified platform, providing automated event detection, classroom analytics, session reports, and intelligent lecture assistance.

## Key Features

### Computer Vision
- Real-time student detection using YOLO26.
- Human pose estimation using YOLO26-Pose.
- Multi-person tracking using ByteTrack.
- Mobile phone usage detection.
- Potential sleeping and head-down behavior detection.
- Standing and classroom departure detection.
- Automated snapshots of detected behavioral events.

### Speech and Lecture Analysis
- Real-time speech transcription using Whisper.
- Continuous audio recording.
- Instructor and student speaker labeling.
- Offensive and non-offensive speech classification.
- Lecture topic relevance analysis.
- Context-aware speech analysis using GPT-4o-mini through Google Gemini.

### Lecture AI Assistant
- Natural language questions about completed classroom sessions.
- Analysis of lecture transcripts and recorded classroom events.
- AI-generated lecture summaries and insights.
- Context-aware responses based on session information.

### Interactive Dashboard
- Live classroom camera feed.
- Real-time visual and speech monitoring.
- Student behavior statistics.
- Instructor speech analytics.
- Session timelines and event snapshots.
- Historical session reports.
- Automated seven-day session retention.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python, JavaScript |
| Object Detection | YOLO26 |
| Pose Estimation | YOLO26-Pose |
| Object Tracking | ByteTrack |
| Computer Vision | OpenCV |
| Speech Recognition | OpenAI Whisper |
| Generative AI | Gemini-3.5-flash-lite |
| LLM Integration | Google Gemini API |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Styling | CSS |
| Version Control | Git, GitHub |

## System Architecture

```mermaid
flowchart TD
    A[Classroom Camera] --> B[YOLO26 and Pose Estimation]
    B --> C[ByteTrack and Behavior Analysis]
    D[Microphone] --> E[Whisper Speech Recognition]
    E --> F[LLM Speech Analysis]
    C --> G[FastAPI Backend]
    F --> G
    G --> H[React Dashboard]
    G --> I[Session Reports]
    I --> J[Generative Lecture AI]
    J --> H
```

## Project Structure

```text
AI_Based_Classroom-Monitoring/
|
|-- classroom-dashboard/
|   |-- backend/
|   |   |-- app.py
|   |   |-- camera_stream.py
|   |   |-- frame_sender.py
|   |   |-- lecture_ai.py
|   |   |-- monitoring_controller.py
|   |   |-- session_archive.py
|   |   |-- speech_store.py
|   |   |-- visual_stats_receiver.py
|   |
|   |-- frontend/
|       |-- src/
|       |-- public/
|       |-- package.json
|       |-- vite.config.js
|
|-- COMPLETE_Lecture_AI_Monitoring.py
|-- monitoring_launcher.py
|-- speech_dashboard_bridge.py
|-- visual_monitor.py
|-- visual_stats_client.py
|-- yolo_frame_client.py
|-- speech_requirements.txt
|-- vision_requirements.txt
|-- .gitignore
|-- README.md
```

## Installation and Setup

### Prerequisites

- Python
- Node.js and npm
- Git
- Webcam and microphone
- Google Gemini API key
- Compatible YOLO26 model weights

### 1. Clone the Repository

```bash
git clone https://github.com/Fatmabashir/AI_Based_Classroom-Monitoring.git
cd AI_Based_Classroom-Monitoring
```

### 2. Configure the Python Environment

```cmd
python -m venv vision-env
vision-env\Scripts\activate
pip install -r vision_requirements.txt
pip install -r speech_requirements.txt
```

### 3. Configure Model Weights

Download the required compatible YOLO26 model weights and place them in the project root.

- yolo26n.pt
- yolo26n-pose.pt
- yolo26s.pt
- yolo26s-pose.pt

Model weights are excluded from version control.

### 4. Configure the API Key

Set your Google Gemini API key in the backend terminal:

```cmd
set Google Gemini_API_KEY=YOUR_API_KEY
```

Never commit API credentials to GitHub.

### 5. Start the Backend

From the project root:

```cmd
cd classroom-dashboard\backend
..\..\vision-env\Scripts\python.exe -m uvicorn app:app --port 8000
```

Backend URL: http://127.0.0.1:8000

### 6. Start the Frontend

Open a separate terminal in the project root:

```cmd
cd classroom-dashboard\frontend
npm install
npm run dev
```

Dashboard URL: http://localhost:5173

## System Workflow

1. Launch the backend and frontend.
2. Enter classroom session information.
3. Start real-time monitoring.
4. Capture and analyze visual and audio information.
5. Display detected events and speech analysis on the dashboard.
6. End the monitoring session
7. Generate and review classroom analytics.
8. Interact with Lecture AI to explore session information.

Privacy and Security

API credentials are managed through environment variables.
Classroom recordings, reports, and model weights are excluded from Git.
Completed session reports are subject to a seven-day retention policy.
Classroom monitoring should only be conducted with appropriate consent and institutional authorization.
Speech analysis through Google Gemini requires transmitting relevant text to an external AI service.
Automated behavior classifications are indicators and should not be treated as definitive assessments of students or instructors.

## Future Enhancements
Fully offline multimodal AI processing.
Improved behavior detection accuracy.
Automatic speaker identification.
Multi-camera classroom monitoring.
Advanced lecture summarization.
Improved performance on resource-constrained devices.
Enhanced privacy-preserving analytics.

## Project Status
Academic AI project under active development.

### Author

Fatma Bashir

GitHub: https://github.com/Fatmabashir