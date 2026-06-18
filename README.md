# ⬡ GSL Assembly Quality Assurance & Verification System

An advanced, real-time computer vision system built to automate quality control on the Gearshift Lever (GSL) assembly line. Utilizing a custom **YOLOv8-seg** instance segmentation model, the application verifies the correct assembly of components and guides operators with interactive video instructions.

---

## 🚀 Key Features

*   **Real-time Instance Segmentation**: Detects and draws pixel-precise color overlays for 8 assembly classes (`gsl_bracket`, `insert`, `rubber_bush`, `rubber_brush`, etc.) using a lightweight YOLOv8-seg model.
*   **Dynamic Quality Control Rules**: Evaluates component counts and ratios (e.g., 2:1 bush-to-insert ratio) in real time to display a green **PASS** or red **REJECT** flag.
*   **Interactive Video Guides**: Replaces static documentation with looping instruction videos (`step1` through `step4`) synced directly to the operator's progress.
*   **Manual Preview & AI Auto-Sync**: Operators can click any checklist card to manually preview guide videos. The system automatically syncs back to the active assembly step once YOLOv8 detects progress.
*   **Premium Dark Mode Interface**: A high-performance, dark-themed Tkinter GUI (`#0f1117`) optimized for automotive shop floors to reduce eye fatigue.
*   **RTSP Camera Book**: Save, load, and manage multiple IP camera stream profiles directly in the dashboard.
*   **Media Recording**: Integrated buttons for taking instant snapshots and recording video streams (using XVID codec) to trace defective assemblies.

---

## 🛠️ Technology Stack

*   **Core**: Python 3.14
*   **Vision & AI**: Ultralytics YOLOv8, OpenCV
*   **GUI Framework**: Tkinter (with multi-threaded execution to prevent UI freezing during inference)
*   **Data Management**: Roboflow (for dataset hosting and auto-annotations)

---

## 📂 Project Structure

```
├── cam_rec_yolo.py         # Main application and Tkinter dashboard
├── best.pt                 # Trained YOLOv8-seg model weights (480px input resolution)
├── step1.mp4               # Assembly Step 1 Guide Video
├── step2.mp4               # Assembly Step 2 Guide Video
├── step3.avi               # Assembly Step 3 Guide Video
├── step4.avi               # Assembly Step 4 Guide Video
├── .gitignore              # Configured to exclude raw datasets/logs while keeping models/videos
└── README.md               # Project documentation
```

---

## ⚙️ Installation & Setup

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/Ravikant-sys/GSL-Assembly-Vision.git
    cd GSL-Assembly-Vision
    ```

2.  **Create a Virtual Environment**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *(If a requirements file is not available, install directly: `pip install ultralytics opencv-python pillow`)*

---

## 🖥️ Running the Application

Start the real-time quality assurance dashboard:

```bash
python cam_rec_yolo.py
```

### Dashboard Guide:
*   Click **LOAD AI** to initialize the YOLOv8 segmentation model.
*   Select **Source** (Webcam index or RTSP IP camera feed) and click **▶ START**.
*   Watch the **ASSEMBLY GUIDE** on the right side. You can click on any card (Step 1-4) to manually preview that assembly step's looping video guide.
*   Assemble parts on the fixture. The system will automatically update the checklist and auto-sync the guide video to your progress!
