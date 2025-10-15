
# Emoji Reactor

A real-time camera-based emoji display application that uses **MediaPipe** and a trained ML model to detect your **facial expressions** and **hand gestures**, then displays corresponding emojis in a separate window.

## Features

# Emoji Reactor

A real-time camera-based emoji display application that uses **MediaPipe** and a trained ML model to detect your **facial expressions** and **hand gestures**, then displays corresponding emojis in a separate window.

## Features

- **Facial Expression Detection**
  - **Smile Detection**: Displays smiling emoji 😊
  - **Straight Face**: Displays neutral emoji 😐

- **Custom Hand Gesture Detection (ML-based)**
  - Detect gestures using a trained `gesture_model.pkl` to trigger custom emojis:
    - Cry 
    - Done 
    - FU (F-You)
    - HMM 
    - TO (Timeout)
    - YEAH 

- **Real-time Processing**: Live camera feed with instant emoji reactions

---

## Requirements

- Python 3.12
- macOS or Windows with a webcam
- Required Python packages (see `requirements.txt`)

---

## Installation

### macOS / Linux

```bash
# Install Python 3.12
brew install python@3.12    # macOS only

# Clone the repo
git clone [https://github.com/](https://github.com/)<your-username>/emoji-reactor.git
cd emoji-reactor

# Create and activate virtual environment
python3.12 -m venv emoji_env
source emoji_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Windows (Command Prompt / PowerShell)
```bash
# Clone or download the repo

# Create and activate virtual environment
python -m venv emoji_env
emoji_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt

```

## Emoji Images & Model
### Ensure the following files are in the project folder:

smile.jpg - Smiling face emoji\
plain.png - Straight face emoji\
cry.jpg - Crying Face emoji\
done.jpg - done face emoji\
FU.jpg - FU emoji\
hmm.jpg - hmmm face emoji \
TO.jpg - Timeout emoji\
yeah.jpg - Yeah emojis

**gesture_model.pkl** - Pre-trained hand gesture recognition model

### Usage
Activate virtual environment:

```Bash

# macOS/Linux
source emoji_env/bin/activate

# Windows
emoji_env\Scripts\activate

``` 
Run the application:

```Bash

python emoji_reactor.py

```
Windows Opened:\
**Camera Feed:** Shows live camera with detection status\
**Emoji Output:** Displays the corresponding emoji based on detected gestures or expressions

Controls:
- Press **q** to quit\
- **Smile** for the smiling emoji\
- Keep a **straight face** for neutral emoji\
- Perform **gestures** to trigger custom emojis

## How It Works
- Face Mesh Detection: Detects smiling vs. straight face
- Hand Gesture Detection (ML Model): Detects gestures from hand landmarks

### Detection Priority:
- Custom Hand Gestures (highest priority)
- Smiling
- Straight Face (default state)

### Customization
#### Adjusting Smile Sensitivity
Edit the SMILE_THRESHOLD value in emoji_reactor.py:

- Decrease (e.g., 0.30) if smiles aren't detected
- Increase (e.g., 0.40) if false positives occur

#### Changing Emoji Images
Replace image files in the project folder with your own:\
smile.jpg, plain.png, and all custom gesture emoji images,etc.

## Troubleshooting
### Camera Issues
- Ensure terminal/editor has camera permissions
- Close other apps using the camera
- Change camera index in cv2.VideoCapture(0) if needed

### Emoji or Model Not Loading
- Ensure all image files are in the same folder as the script
- Ensure gesture_model.pkl is present

### Detection Issues
- Good lighting and clear visibility of face and hands
- Adjust SMILE_THRESHOLD or retrain ML model if needed

## Technical Details
- OpenCV: Camera capture and display
- MediaPipe FaceMesh & Hands: Landmark detection
- Custom ML Model: Hand gesture recognition
- Real-time RGB conversion and landmark processing

## Dependencies
- opencv-python
- mediapipe
- numpy
- scikit-learn

See requirements.txt for installation and requirements-lock.txt for pinned versions.

## License
MIT License - see LICENSE file for details\
Original project by [Aaron Hub Hachen](https://github.com/aaronhubhachen), heavily modified by [SIDBAD](https://github.com/Sidbad12).
