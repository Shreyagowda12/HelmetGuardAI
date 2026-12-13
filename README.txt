HELMETGUARDAI — COMPLETE LOCAL PROJECT

This package includes the actual best.pt file provided by you, in model\best.pt.
It does not retrain, replace, or modify your trained checkpoint.

WHAT IT DOES
- Uses your uploaded trained YOLO classification model for PROPER vs IMPROPER helmet-wearing classification.
- Accepts JPG, JPEG, PNG and WEBP images from the internet or your computer.
- Supports a browser webcam still-image snapshot (not continuous CCTV/live video).
- Displays prediction, class probabilities, confidence, inference time and actual runtime device.
- Saves each prediction and an app-owned copy of the image to a local SQLite database/folder.
- Offers prediction history, verified-label correction, CSV export, and controlled history deletion.
- Keeps original held-out test-set results separate from external-image metrics.
- Calculates external accuracy, macro precision, macro recall and macro F1 only after the correct labels are verified.
- Has no requirement for a remote API key; prediction is local.

THREE-CLASS RESULTS (PROPER / IMPROPER / NO HELMET / UNABLE TO DETERMINE)
- The app now shows "Proper Helmet Detected.", "Improper Helmet Wearing.", "No Helmet Detected" or "Unable to determine", with confidence and class probabilities.
- A result whose top probability is below 60% (UNDETERMINED_THRESHOLD in helmet_logic.py) is reported as UNABLE TO DETERMINE instead of being forced into a class.
- NO HELMET is reported only when the loaded model has a no-helmet class. The model currently in model\best.pt has only IMPROPER and PROPER, so it cannot detect a missing helmet; the app warns about this. To get real NO HELMET detection, train a 3-class model: see training\TRAINING_GUIDE.md (dataset layout, prepare_dataset.py, train_3class.py, evaluate_model.py). Put the new best.pt in model\ and the app enables the third class automatically.
- Tests: python -m unittest discover -s tests -v

IMPORTANT MODEL LIMITATIONS
The checkpoint currently in model\best.pt is a two-class whole-image classifier: PROPER and IMPROPER. It has no explicit NO_HELMET or unrelated-image class. Therefore it will usually choose one of the two labels even for an unfamiliar or irrelevant image unless the confidence is below the threshold. It gives one result per image, not one per person. Confidence is not accuracy and high-confidence mistakes are possible. The frontend cannot guarantee correct classification of every image from the internet or camera.

The app can calculate external accuracy only for images with a trustworthy ground-truth label. Leave the label unverified if you do not know the correct answer. Do not label an image according to the model's prediction just to create a higher score.

HELD-OUT RESULTS
The dashboard displays the project owner's previously reported held-out results for 2,876 test images: 99.90% accuracy, 99.90% precision, 99.89% recall and 99.90% macro F1. These are fixed historical values and are not recalculated by this app. They must be independently checked against the actual held-out data before being used in a paper or formal submission.

INSTALL (ONE TIME)
1. Extract this ZIP to a folder, e.g. C:\Users\pc\OneDrive\Desktop\HelmetGuardAI_Complete_Project
2. Double-click INSTALL_REQUIREMENTS.bat, or open PowerShell in this folder and run:
   python -m pip install -r requirements.txt

RUN
Double-click START_HELMETGUARDAI.bat, or in PowerShell run:
   python -m streamlit run app.py
Then open http://localhost:8501 if it does not open automatically.

YOUR EXISTING WINDOWS PYTHON
If Python 3.12 is installed at %LocalAppData%\Programs\Python\Python312\python.exe, the BAT files use it automatically.

DATA STORAGE
- Database: data\helmet_predictions.db
- Copies of analyzed uploads: data\uploads\
These folders are created automatically. The database is local to this folder and will persist across restarts.
Deleting app history does not touch model\best.pt or your original research dataset.

MODEL FILE
The actual trained checkpoint provided in this conversation is included at model\best.pt.
SHA-256: 64b9c5242680c6d0fd1e084aca5b7e1b27cb1be8878b91f55003e9a34d6e8c36

TROUBLESHOOTING
- If model loading fails, check that model\best.pt exists and requirements installed successfully.
- If a known held-out test image predicts incorrectly, first verify that this same checkpoint was used for the reported metrics and that model class names are PROPER/IMPROPER.
- If known test images predict correctly but external images fail, this may be a real-world distribution shift. Collect independently labeled external examples, measure results, inspect errors, and then consider a carefully evaluated training update.
- If Windows reports a port conflict, stop the other Streamlit process with Ctrl+C and rerun the BAT file.

CURRENT IMAGE SCREENING
The app checks decoded image format and size, then runs the bundled person detector
at model/person.pt. Files must be JPG, PNG or WEBP, at most 20 MB and 24 megapixels.
A scene with no detected people is rejected. Multiple detections, a small or weak
detection, or unavailable models produce UNABLE TO DETERMINE. Screening outcomes
are displayed and do not enter the helmet prediction history.
The bundled best.pt supports a fit check for one clearly visible person.
Upload a photo of one person wearing a helmet, then click
Analyze and Save Result. The model reports PROPER or IMPROPER when its top
score reaches 70%. Lower scores are reported as UNABLE TO DETERMINE.
The head-status detector checks for bare heads before fit classification. A supported helmet detection or crash-helmet context score enables a fit check. Ambiguous presence returns UNABLE TO DETERMINE.
See training/TRAINING_GUIDE.md for model training and installation. The generic detector checks
for a person. Rider relevance, visibility of the head and helmet, and proper
fit must be verified with labeled evaluation images.

VS CODE POWERSHELL
1. Open the project folder containing app.py in VS Code.
2. Open Terminal > New Terminal and run:
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
3. Open http://localhost:8501. Stop an earlier local instance first if needed.

BULK IMAGE ANALYSIS
Use Browse files or drag several images into the uploader. Select Show results
to process the batch and display a table with one row per file. Processing is
sequential. Invalid files receive their own result and processing continues.
The 20 MB upload limit applies per file. The uploader has no application-level
file-count cap. Available memory and processing time limit practical batch size.
A batch shares the selected image source. Verify individual labels in History.

BICYCLE HELMETS
The app reports BICYCLE HELMET DETECTED when the helmet presence check and
both image views support that result. This result indicates presence. The
current fit classifier was trained for motorcycle helmets. Bicycle fit and
strap fastening require a separate labeled dataset.
