# HelmetGuardAI test cases and results

Executed on 26 November 2026. Streamlit AppTest supplied the image bytes to the upload widget and clicked Analyze where enabled. The app used the real CPU checkpoints in an isolated project copy with an empty database.

| ID | Input image | Expected result | Actual result | Status |
| --- | --- | --- | --- | --- |
| TC01 | Verified single rider with correctly fitted helmet | PROPER | No validated three-class checkpoint and labeled test fixture available | Blocked |
| TC02 | Verified single rider with visibly incorrect fit or fastening | IMPROPER | No validated three-class checkpoint and labeled test fixture available | Blocked |
| TC03 | Verified bareheaded person | NO HELMET | Bundled classifier has no NO HELMET class | Blocked |
| TC04 | Saved standalone full-face helmet photo | INVALID IMAGE with no person detected | INVALID IMAGE, no person detected | Pass |
| TC05 | Generated teal PNG without people | INVALID IMAGE with no person detected | INVALID IMAGE, no person detected. Other unrelated categories need fixtures. | Pass for this input |
| TC06 | Verified riders across camera viewpoints, lighting, and helmet designs | Classify each correctly when the fit is visible | No validated checkpoint or labeled cross-environment benchmark available | Blocked |
| TC07 | Original group upload from the screenshot | Screen for multiple people and abstain until individual results are supported | UNABLE TO DETERMINE, multiple people may be visible. Per-person helmet status remains unavailable. | Pass for abstention |
| TC08 | Text bytes supplied with an image filename | INVALID IMAGE and Analyze unavailable | INVALID IMAGE, Analyze disabled | Pass |
| TC09 | Saved single-person motorcycle helmet photo | With the bundled classifier, abstain and expose diagnostic scores | UNABLE TO DETERMINE, diagnostic score expander present | Pass |
| TC10 | Synthetic raw dataset with one image per class | Split fails before writing empty validation or test output | Exit 1 with no output directory | Pass |
| TC11 | Blurry rider image shown in the supplied dashboard screenshot | Do not mark Pass from model confidence alone; inspect a sharp image and independently confirm helmet fit | Dashboard showed IMPROPER at 97.26%; the rider/helmet detail is motion-blurred, so improper fit cannot be confirmed from this image | Review required; exclude from verified accuracy |

For every prediction check, keep the expected result (based on an independent visual review or trusted label) separate from the actual model output. Record confidence as model output only. When the rider's helmet fit, fastening, or strap is not clearly visible, use **Unverified / review required** as the expected result and do not mark the case Pass. Retake or replace blurry samples with a sharp, well-lit rider image before evaluating fit.

All 22 unit tests passed. All 8 Python files parsed. The AppTest cases ran without app exceptions and produced zero prediction-history rows. The synthetic checks and diagnostic outputs measure workflow behavior. Accuracy on verified proper, improper, and bareheaded subjects remains unmeasured. Webcam capture and speech require browser verification.

## Training data needed

Collect independently labeled single-person images covering correctly worn helmets, visibly incorrectly worn helmets, and bare heads. Include diverse lighting, viewpoints, distances, and helmet designs. Record source or session identity and keep each source in a single split across all classes. Keep a separate external test set. Use standalone helmets and unrelated scenes to test the person screen. For per-person output on groups, build and validate a detector or crop-based pipeline using person or head annotations and per-person helmet labels.

## Changed files

- `app.py` and `image_screening.py` implement upload decoding, person screening, and explicit results.
- `model/person.pt` adds the generic person detector. `model/MODEL_INFO.txt` records its provenance and hash.
- `training/prepare_dataset.py` rejects incomplete splits before writing and flags empty test classes during audit.
- `tests/test_image_screening.py` covers decoding and screening decisions.
- `README.txt` includes the current behavior and VS Code PowerShell commands.
- `TEST_RESULTS.md` records the executed cases and remaining validation.

## Follow-up dataset and live dashboard checks

### 1. Restore person screening

The running app used this project folder. A prior missing-detector response could
remain cached after person.pt became available. The app now checks the file before
using the model cache and keys the detector by checkpoint path, size, and timestamp.
Restarted the app at http://localhost:8501 using the project configuration.

### 2. Inventory the supplied images

| Folder | Images | Unique SHA-256 | Extra exact copies |
| --- | ---: | ---: | ---: |
| Sample data | 18 | 18 | 0 |
| Incorrect way | 14,536 | 6,106 | 8,430 |
| Correct way | 14,180 | 5,380 | 8,800 |

All image files could be read for hashing. There were no exact hash matches between
the folders. Visual spot checks of six images from each of the eight helmet-type
folders found repeated scenes, rotations, and color changes. Exact hashes cannot
exclude leakage from those variants. Some samples do not clearly show helmet fit.
The supplied sample set includes repeated bareheaded group photos, but it provides
no independent, labeled single-person no-helmet dataset.

### 3. Retest the screenshot in the live browser

| Input | Expected | Actual | Status |
| --- | --- | --- | --- |
| Helmet held in hands, from the screenshot | INVALID IMAGE | UNABLE TO DETERMINE. The detector produced two person candidates at about 56% and 32%. | Fail for invalid-image rejection |
| Standalone full-face helmet from Sample data | INVALID IMAGE | INVALID IMAGE with no person detected. | Pass |

The first result is a person-detector false positive. The app abstained from
classifying helmet fit. Reliable rejection on this type of close-up requires
wearer or head detection validated against hand-held helmets and similar negatives.

### 4. Prepare a credible training and validation set

1. Keep the original folders. In a working copy, remove exact duplicates and
   identify the original capture or session for every remaining image.
2. Review the proper and improper labels against a written fit and strap rubric.
   Mark images with insufficient visibility as uncertain.
3. Add independently captured, labeled single-person bareheaded images with
   backgrounds and viewpoints matched to helmet-wearing images. Keep group photos
   and standalone helmets as separate screening tests.
4. Group by capture session across all classes. Split before augmentation and
   apply augmentation only to training. Check overlap before training.
5. Train and evaluate a three-class checkpoint. Keep new external images for
   final testing and report class support, confusion matrix, and abstention rate.
   Keep the current checkpoint until the replacement passes those checks.

No new helmet classifier was trained on these folders. The class coverage and
source grouping are insufficient for a meaningful three-class validation run.

### 5. Audit the interface

Replaced app-authored emoji with SVG icons and plain text widget labels. Added a
neutral light theme, bounded content width, adaptive columns, restrained result
colors, and a responsive preview. Moved optional metadata into an expander.
History, webcam input, model metrics, and speech controls remain available.

Live Chrome verification passed at viewport widths of 390, 768, and 1,440 px.
The preview stayed within the viewport and the content was capped at 1,216 px
on desktop. The Analyze, History, and Model metrics tabs opened without app
exceptions. All 22 unit tests passed. The original best.pt SHA-256 still matches
the project model documentation.

### Fit check with the bundled two-class model

A visible, worn helmet can now be confirmed for the current upload before
running the fit classifier. The person screen still rejects scenes without a
detected person and abstains on groups. The fit classifier uses a 70% decision
threshold. This threshold is a manual-review rule, not a measured accuracy rate.

Isolated Streamlit AppTest with the real models produced the following outcomes:

| Image | Helmet confirmed | Result |
| --- | --- | --- |
| image1247.jpg from Correct way | Yes | PROPER |
| Image 28126.jpg from Correct way | Yes | PROPER |
| image20673.jpg from Incorrect way | Yes | IMPROPER |
| External rider photo helmet.jpg | Yes | UNABLE TO DETERMINE (63.96% IMPROPER score) |
| Motorcycle without a visible rider | No | INVALID IMAGE |
| Original group photo | Yes | UNABLE TO DETERMINE |
| image1247.jpg | No | UNABLE TO DETERMINE; confirmation requested |

All 23 unit tests passed. The source file for the building screenshot was not
available at the checked location, so the no-person test used a motorcycle-only
image. The external rider photo is still unresolved for fit. Automatic no-helmet
classification still requires a validated three-class checkpoint.

### Automatic head screening and screenshot regression checks

Streamlit AppTest used isolated storage and real checkpoints. The bareheaded
WhatsApp portrait returned NO HELMET. helmet.jpg returned PROPER using the
detected helmet crop. image24112.jpg and image20673.jpg returned IMPROPER
and are from the Incorrect way folder. image9993.jpg and image7827.jpg returned
PROPER. The external stock image of a person holding a helmet at head level
returned IMPROPER. The strap is visibly hanging, and its fastening has no
independent ground-truth label. Motorcycle-only and standalone helmet inputs
returned INVALID IMAGE. The group photo and hands-only close-up returned
UNABLE TO DETERMINE. Group-level abstention remains intentional. The hands-only
example still misses the desired INVALID IMAGE category. These individual tests
do not establish general accuracy or strap-fastening verification.

### Bicycle regression and new fit-model evaluation

The candidate used 512 exact-deduplicated images from the supplied motorcycle
folders. It trained on full-face and half-face styles (256 images), selected
regularization on modular helmets (128), and tested once on off-road helmets
(128). Labels came from the supplied folders. Capture-session IDs and independent
strap labels were unavailable. The candidate reached 100% training accuracy,
53.13% validation accuracy, and 43.75% test accuracy. It also predicted IMPROPER
for the bicycle screenshot. The candidate is recorded under training/fit_validation
as an experiment excluded from app inference.

The app uses a separate CLIP bicycle presence screen before motorcycle fit
classification. Its 0.02 two-view similarity margin was selected during
regression development using the supplied bicycle case and local controls.
A subsequent check routed 0 of 128 held-out motorcycle images to bicycle.
That check measures motorcycle false routing only. Bicycle recall and bicycle
fit accuracy have no independent estimate.

Final real-model app checks:

| Input | Result |
| --- | --- |
| Bicycle rider from the latest screenshot | BICYCLE HELMET DETECTED |
| Motorcycle images 9993 and 7827 | PROPER |
| Motorcycle images 20673 and 24112 | IMPROPER |
| External motorcycle rider in helmet.jpg | PROPER |
| Bareheaded portrait | NO HELMET |
| Standalone helmet and motorcycle without a rider | INVALID IMAGE |
| Group photo and close-up of hands around a helmet | UNABLE TO DETERMINE |
| Stock image of a person holding a helmet at head level | IMPROPER; ground-truth fit remains unresolved |

The live browser showed a results table after importing two files. An earlier
isolated run processed 203 files and confirmed that a second click did not
duplicate prediction records. All 23 unit tests passed.

### Batch previews and pose coverage

The live browser showed both selected thumbnails before analysis and displayed
one row per file after Show results. The gallery renders 12 thumbnails per page.
The detector now checks a padded upper-body view so off-center helmet details
can reach the presence classifier. A detected helmet without a visible wearer
reports HELMET DETECTED and skips fit assessment. Unsupported content and
unreadable files still report INVALID IMAGE. Group scenes show individual
presence results from left to right. Occlusion and small heads can still leave
some rows uncertain. Group outcomes stay outside image-level accuracy metrics.

OIP.webp remains IMPROPER. Both the original image and its helmet crop produced
that label, so the remaining issue is in the fit model. The prior fit candidate
failed the held-out style test and remains excluded.

Two labeled motorcycle images were each tested with a 16-degree camera tilt,
reduced brightness, simulated rain and simulated snow. Six of eight results
matched the source label. The proper image became uncertain in low light.
The improper image under simulated snow returned HELMET DETECTED without a fit
verdict. This exercise covers input perturbations only. Real rain, real snow,
rear views and visibly labeled half-helmet fit remain unvalidated.

### Full-image helmet matching for groups

The traffic photo from Screenshot 2026-11-26 202445.png now yields five
HELMET DETECTED rows for five detected people. Full-image head detections
are associated one-to-one with upper-body regions before the crop fallback.
The result describes presence. A crowded scene can still contain hidden or
missed people, and strap fastening remains outside this group check.
The hands-only close-up stayed UNABLE TO DETERMINE and the standalone
helmet stayed HELMET DETECTED. Three new tests cover overlapping people,
duplicate associations, and objects near the waist.

### Missing head-model methods and sideways uploads

The live process had retained an earlier head-model instance in the Streamlit
resource cache. The current source defines both helmet_object and group_helmets.
Cache keys now include the class identity and source digest, and the local
server was restarted. Prediction errors appear inside the result panel.

The original image20675.jpg and image20692.jpg both reached IMPROPER after
quarter-turn retry. The unrelated artwork reached INVALID IMAGE. The traffic
photo still yielded five helmet detections. The bareheaded group photo
completed in the live browser and returned two POSSIBLE NO HELMET results and
one false HELMET DETECTED result. This last row remains a model limitation.
