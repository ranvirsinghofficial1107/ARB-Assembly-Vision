# TATA Motors
# AI Anti-Roll Bar (ARB) Assembly Verification Project
## Comprehensive Project Report
### Scalable Computer Vision Quality Control for Industrial ARB Assembly Verification

**Prepared for:** Engineering Leadership & Technical Team  
**Subject:** Multi-threaded Local GUI, YOLOv8 Inference Engine, and System Architecture  
**Report Type:** Technical & Business Project Report  

---

## Table of Contents

*   **Chapter 1**: Executive Summary & Business Value
*   **Chapter 2**: Problem Statement
*   **Chapter 3**: System Architecture Overview
*   **Chapter 4**: The Frontend UI & Interactive Assembly Guides
*   **Chapter 5**: Deep Dive: Threaded Local Controller & Real-Time Inference
*   **Chapter 6**: The AI Vision Model (YOLOv8 Custom Object Detection)
*   **Chapter 7**: Scaling for the Factory Floor
*   **Chapter 8**: Future Roadmap & Intern Handoff
*   **Chapter 9**: Conclusion
*   **Appendix A**: Glossary of Technical Terms
*   **Appendix B**: Code & Component Configuration Reference
*   **Appendix C**: Illustrative Prediction and Decision Logic Example
*   **Appendix D**: Acknowledgments

---

## Chapter 1: Executive Summary & Business Value

### 1.1 Overview
The TATA Motors AI Anti-Roll Bar (ARB) Assembly Verification Project represents a focused, high-impact application of computer vision technology to a critical checkpoint in automotive suspension manufacturing. The anti-roll bar assembly is a complex mechanical system consisting of ten distinct components, including high-tensile fasteners, dampers, and levers. A single error in the orientation of a rubber damper or a single missing nylon lock nut can lead to downstream component failure, compromised vehicle dynamics, or warranty claims. 

This project replaces manual inspection with an automated, camera-driven verification system built on a custom-trained YOLOv8 object detection model and a multi-threaded desktop GUI. The system runs locally on a MacBook Air M4, utilizing Apple Silicon hardware acceleration to achieve real-time, low-latency defect detection and step-by-step assembly guidance.

### 1.2 The Business Problem in Brief
On the TATA Motors assembly line, suspension components are assembled at a high rate. Human operators must verify that the bar, dampers, hinges, levers, and various combinations of washers and nuts are correctly placed and fastened before the sub-assembly is mounted to the vehicle chassis. Under factory conditions, this task is prone to "vigilance decrement"—the natural decline in human visual inspection accuracy over a shift due to eye strain and monotony. 

Misconfigured fasteners (such as using a standard flange nut instead of a nylon lock nut on high-stress linkages) are difficult to spot visually but carry severe consequences if they escape the assembly line.

### 1.3 The Automated Solution
The project introduces an intelligent workstation camera that continuously monitors the assembly fixture. As the operator places each component, the AI pipeline:
1. Detects and classifies the parts in real time.
2. Cross-references the parts against a predefined bill of materials (BOM) and assembly rules.
3. Automatically updates a visual checklist.
4. Synchronizes looping video guides to show the operator the correct instructions for the active step.
5. Flags a green **PASS** or red **REJECT** overlay on the video feed.

### 1.4 ROI and Quality Control Impact
*   **Defect Escape Reduction**: Catching missing washers or loose lock nuts at the assembly station costs pennies to fix, whereas letting a defect escape to final testing or a customer vehicle costs orders of magnitude more in rework, logistics, and brand reputation.
*   **Throughput & Productivity**: Eliminating manual inspection checklists speeds up station cycle times, allowing operators to focus entirely on the physical assembly work.
*   **Consistency**: The AI applies the exact same criteria to switch and component verification 24/7, removing the human-to-human variability inherent in manual inspection.

### 1.5 Team Collaboration and Division of Labor
The software architecture decouples presentation logic from computational processing. The presentation layer handles the Tkinter GUI widgets, video rendering, and operator feedback, while a dedicated background worker thread manages OpenCV camera streams, image preprocessing, and YOLOv8 inference. This clean separation allowed for parallel testing and debugging of the UI widgets independently of the machine learning pipeline.

### 1.6 Current Status
The custom YOLOv8 model has been trained on a dataset generated via Roboflow and is deployed locally. The multi-threaded GUI is fully functional, capable of real-time camera capture, and validated to compile and run on the MacBook Air M4 platform. 

### 1.7 Strategic Alignment with Quality Objectives
Modern automotive quality frameworks (such as WCM/Six Sigma) emphasize moving inspection as far upstream as possible. By placing an AI inspector directly at the assembly station, TATA Motors prevents defective sub-assemblies from moving down the line, adhering to the "Do Not Accept, Do Not Create, Do Not Pass" quality philosophy.

### 1.8 Why This Project Is a Template, Not Just a Point Solution
The underlying multi-threaded Tkinter-YOLO code pattern is highly reusable. Because the visual rules, class names, and step transitions are declared separate from the core camera loop, this system can be adapted to other assembly lines (e.g., engine accessories, brake brackets) simply by swapping the model file (`best.pt`) and updating the checklist rules.

---

## Chapter 2: Problem Statement

### 2.1 The Nature of ARB Assembly in Industrial Production
An Anti-Roll Bar (ARB) assembly consists of ten critical classes of components that must be installed in a strict sequence:
1.  **`bar`**: The primary stabilizer bar.
2.  **`rubber_damper`**: Two split rubber sleeves that damp vibrations.
3.  **`hinge`**: Two metal bracket clamps that secure the dampers to the chassis.
4.  **`bell_crank_lever`**: Two control linkages connected to the ends of the bar.
5.  **Fasteners**: A complex set of high-strength components:
    *   `hex_flange_bolt` ($\ge 4$ for hinge mounts).
    *   `flange_nut` ($\ge 4$ for hinge mounts).
    *   `high_tensile_bolt` ($\ge 2$ for linkage mounts).
    *   `nylon_lock_nut` ($\ge 2$ for high-vibration linkage pivots).
    *   `washer` ($\ge 6$ distributed under pivot joints).
6.  **`gloves`**: Safety compliance check to ensure the operator is wearing protective gloves.

### 2.2 Why Manual Inspection Falls Short
*   **Visual Similarity of Fasteners**: Hex flange bolts and high-tensile bolts look very similar under industrial lighting, as do flange nuts and nylon lock nuts. Distinguishing between them manually under time pressure is highly error-prone.
*   **Vigilance Decrement**: Monotonous visual checking on high-speed lines leads to fatigue-induced slip-ups, where operators overlook missing washers or incorrectly placed dampers.
*   **Lighting and Reflections**: Metallic parts create harsh specular reflections, making it difficult for operators to visually verify that threads are fully seated or washers are present.

### 2.3 Consequences of Verification Failure
If an incorrect nut (e.g., standard flange nut instead of a nylon lock nut) is used on the bell crank lever pivot, the joint can loosen due to road vibrations. This leads to suspension play, noise, and eventual detachment of the stabilizer linkage, directly compromising vehicle safety and control.

### 2.4 The Case for a Computer Vision Solution
An automated camera system powered by YOLOv8 does not suffer from fatigue. By extracting and evaluating class features at the pixel level, the model applies consistent detection criteria to every single assembly, verifying that all washers, nuts, and dampers are present in their correct counts before the system issues a **PASS** flag.

### 2.5 Defining Success for the Verification System
Success is defined by minimizing the **False Negative Rate (FNR)**—the system must never classify an incomplete or incorrect assembly as a **PASS**. A false positive (flagging a correct assembly for operator review) only costs a few seconds of verification time, whereas a false negative is a critical defect escape.

### 2.6 Scope Boundaries of the Problem
The system is designed to verify the presence, counts, and basic sequence of the ten defined components. It does not measure micro-millimeter dimensional tolerances, paint/surface scratch defects, or torque values.

---

## Chapter 3: System Architecture Overview

### 3.1 The Decoupled Client-Server Philosophy
Although deployed locally as a standalone application on a MacBook Air M4, the system maintains a decoupled architecture. The frontend UI thread is isolated from the inference worker thread. They communicate via thread-safe queues and shared variables protected by mutex locks.

### 3.2 Why Decoupling Matters Here Specifically
Running deep learning inference (YOLOv8) on a camera stream is a computationally intensive task. If inference is run on the main thread, the GUI will freeze during execution, leading to a stuttering video feed and unresponsive buttons. Decoupling ensures the UI remains butter-smooth ($30\text{ fps}$) while the background thread processes frames as fast as the hardware allows.

### 3.3 High-Level Component Map
*   **Presentation Layer**: Tkinter dashboard displaying the camera feed, active step description, and the quality assurance checklist.
*   **Control Layer**: Multi-threaded execution manager, handling frame capture, thread locking, and UI update polling.
*   **Inference Layer**: Custom YOLOv8 engine compiled and optimized to run locally on Apple Silicon MPS (Metal Performance Shaders) or CPU.

### 3.4 The Request/Inference Lifecycle, Conceptually
1.  **Frame Capture**: Background thread pulls a raw frame from the selected camera device.
2.  **Model Inference**: The frame is downscaled (to $320\text{px}$ for real-time speed) and fed into the YOLOv8 model.
3.  **BOM Counting**: The model returns detection boxes and class indices. The system parses them into a counts dictionary.
4.  **Rule Evaluation**: The rules engine compares counts to the target values for the active step.
5.  **State Sync**: The thread updates the global `class_counts`, `current_step`, and `rules_status` variables under a thread lock, and triggers a GUI refresh.

### 3.5 Why This Architecture Scales
If TATA Motors decides to deploy this system across multiple stations, the local dashboard can be modified to send camera frames to a centralized server running a FastAPI YOLO backend, without changing the layout or behavior of the operator interface.

### 3.6 Design Principles Applied Throughout the System
*   **Stateless Inference**: Each frame is evaluated independently to avoid drift or error accumulation.
*   **Thread Safety**: Mutex locks (`threading.Lock()`) prevent race conditions when the GUI thread reads data currently being updated by the inference thread.
*   **Fail-Safe UI**: If the camera disconnects, the UI displays a `[ NO SIGNAL ]` fallback rather than crashing.

### 3.7 A Note on Maintainability
All component labels, BGR mask colors, and quality rules are declared in a centralized configuration block at the top of the GUI script, allowing future maintainers to easily add new parts or adjust thresholds.

---

## Chapter 4: The Frontend UI & Interactive Assembly Guides

The user interface is built using a premium dark-themed Tkinter layout, designed to reduce eye strain on the factory floor.

| UI Section | Visual Styling | Functionality |
| :--- | :--- | :--- |
| UI Section | Visual Styling | Functionality |
| Header Bar | Background: #181b23, Text: Teal #00d4aa | Displays system title, connection status, and current FPS. |
| Left Sidebar | Scrollable panel, Background: #181b23 | Contains checklist status, device scanner, and AI control toggle. |
| Center Panel | Background: #0f1117, Video label: Black | Displays live webcam feed with overlay bounding boxes. |
| Right Panel | Background: #181b23 | Displays looping step-by-step assembly guides synced to active steps. |

### Assembly Step Video Guides
To guide the operator, the right sidebar dynamically plays reference videos (`step1.mp4`, etc.) matching the active assembly step. If an operator is confused by a step, they can click any card in the checklist to manually preview that step's video guide. The system automatically resumes tracking and syncs back to the active step once the camera detects progress.

---

## Chapter 5: Deep Dive: Threaded Local Controller & Real-Time Inference

The heart of the application is the `_feed_loop()` worker thread inside the main GUI controller.

### 5.1 Multi-Threaded Video Capture
The background thread continuously runs a loop that pulls frames using OpenCV. Because the camera capture and model inference run in this isolated thread, any delay in processing does not block the UI from redrawing, keeping user interactions responsive.

### 5.2 Thread Locks and State Synchronization
To prevent data corruption, access to the current frame and prediction statistics is wrapped in a thread lock.

### 5.3 Real-Time Quality Rules Evaluation
The background thread evaluates the physical state of the assembly using a set of rules:
*   Check if the base bar is present.
*   Check if both rubber dampers are mounted.
*   Check if hinge clamps are present.
*   Check if linkages are attached.
*   Check if all fasteners (bolts, nuts, and washers) are installed.

These boolean results are passed to the GUI to update the red/green checklist items.

---

## Chapter 6: The AI Vision Model

### 6.1 Object Detection vs. Image Classification
A simple image classification model would only output if the overall assembly is "Good" or "Bad", without telling the operator *why*. By using object detection, the YOLOv8 model outputs the exact location and category of every component, enabling the system to report: *"Hinges are present, but 2 washers are missing."*

### 6.2 YOLO: You Only Look Once
The system uses the **YOLOv8 Nano (yolov8n.pt)** architecture. YOLOv8 is a single-pass detector that predicts bounding boxes and class probabilities simultaneously, enabling high-speed processing on edge hardware.

### 6.3 Local GPU Acceleration via Apple Metal (MPS)
To achieve low-latency processing, the training and inference pipeline utilizes **Metal Performance Shaders (MPS)**, which exposes the unified memory and GPU cores on Apple Silicon (M4). The training script configures this automatically, reducing local inference latency to just $10\text{--}20\text{ ms}$ per frame.

### 6.4 Training Data Considerations
The model was trained on a dataset exported from Roboflow containing:
*   Varying light conditions to handle shop floor lighting changes.
*   Specular reflections on metallic surfaces.
*   Diverse angles to handle slight alignment variations on the mounting fixture.

---

## Chapter 7: Scaling for the Factory Floor

### 7.1 Concurrency on the Shop Floor
While a single station runs comfortably on a local computer, scaling to multiple lines requires a centralized server. The stateless design of the YOLOv8 inference pipeline means that frames can be sent to a central FastAPI backend server equipped with a dedicated NVIDIA GPU, allowing a single server to handle multiple station cameras simultaneously.

### 7.2 CPU vs. GPU Benchmarks
On a standard CPU, YOLOv8 inference can take up to $100\text{--}150\text{ ms}$, which causes visual lag. Running on Apple Silicon GPU (MPS) or NVIDIA CUDA GPUs reduces inference latency to $<20\text{ ms}$, ensuring real-time feedback for the operator.

---

## Chapter 8: Future Roadmap & Intern Handoff

### 8.1 Current Accomplishments
*   Multi-threaded local Tkinter GUI adapted for ARB assembly rules.
*   YOLOv8 object detection model trained on custom ARB classes.
*   Checklist validation logic and step-guide synchronization completed.

### 8.2 Containerization with Docker
The next deployment stage involves containerizing the application using **Docker**. This packages the Python environment, PyTorch, OpenCV, and Tkinter configurations into a portable container that runs identically across different factory server operating systems.

### 8.3 Intern Handoff Scope
The incoming engineering intern will:
1.  Write the `Dockerfile` for the local/server environments.
2.  Configure GPU passthrough so the Docker container can access the host's GPU acceleration (CUDA/MPS).
3.  Deploy a test container on a secondary factory workstation to verify camera inputs.

---

## Chapter 9: Conclusion

The AI Anti-Roll Bar (ARB) Assembly Verification Project shows how computer vision can automate quality control on the shop floor. By replacing manual inspection with a real-time YOLOv8 detector, TATA Motors reduces the risk of defect escapes, increases line throughput, and ensures suspension assemblies comply with safety standards. The modular, multi-threaded codebase provides a robust framework that can be easily adapted to other assembly lines in the future.

---

## Appendix A: Glossary of Technical Terms

*   **MPS (Metal Performance Shaders)**: Apple's hardware-accelerated framework that allows PyTorch to run computations on Apple Silicon GPUs (M1/M2/M3/M4).
*   **YOLOv8**: "You Only Look Once" version 8, a state-of-the-art real-time object detection model.
*   **BOM (Bill of Materials)**: The complete list of components required to assemble the anti-roll bar.
*   **AVFoundation**: The default macOS system framework used to capture video from connected USB and built-in cameras.
*   **Thread Lock (Mutex)**: A synchronization mechanism that prevents multiple threads from writing/reading shared memory at the same time, preventing race conditions.

---

## Appendix B: Code & Component Configuration Reference

The following list maps the internal class indices predicted by the YOLOv8 model (`names` inside `data.yaml`) to the variables and labels used in the GUI:

*   **`bar`**: Index 0
*   **`bell_crank_lever`**: Index 1
*   **`flange_nut`**: Index 2
*   **`gloves`**: Index 3
*   **`hex_flange_bolt`**: Index 4
*   **`high_tensile_bolt`**: Index 5
*   **`hinge`**: Index 6
*   **`nylon_lock_nut`**: Index 7
*   **`rubber_damper`**: Index 8
*   **`washer`**: Index 9

---

## Appendix C: Illustrative Prediction and Decision Logic Example

When a frame is captured, the YOLOv8 model outputs a structure representing detected objects, including their bounding box coordinates, class confidence levels, and predicted category IDs.

### Evaluation Engine:
1.  **Count Detections**: E.g., `{"bar": 1, "rubber_damper": 2, "hinge": 1}`.
2.  **Evaluate Checklist**:
    *   `bar_ok` = `True` (1/1 detected)
    *   `damper_ok` = `True` (2/2 detected)
    *   `hinge_ok` = `False` (1/2 detected)
3.  **Determine Active Step**: Since `hinge` count is $< 2$, the system stays on **STEP 3** and displays: *"Place 2 hinge clamps over the dampers (1/2 placed)"*.

---

## Appendix D: Acknowledgments

This project was built using the open-source libraries **Ultralytics YOLOv8** and **OpenCV**. Special thanks to the TATA Motors Quality Assurance and Production teams for defining the suspension assembly specifications and providing fixture access for dataset collection.
