# Semantic Segmentation App

This project is a simple semantic / instance segmentation demo (Mask R-CNN) with a backend and Streamlit UI.

## Project Structure

- `main.py` / `backend.py` / `segmentation_service.py` / `util.py`: Core application code.
- `streamlit_app.py`: Streamlit frontend.
- `models/`: Folder for ML models (ignored by Git).
  - `mask_rcnn_inception/`: Mask R-CNN model for COCO.
    - `class.names`
    - `frozen_inference_graph.pb`
    - `mask_rcnn_inception_v2_coco_2018_01_28.pbtxt`

Your code expects these files to exist under `models/mask_rcnn_inception/`.

---

## 1. Python Environment Setup

1. Create / activate a virtual environment (optional but recommended):
   ```bash
   python -m venv myenv
   myenv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirments.txt
   ```

---

## 2. Setting Up the `models` Folder

The repository does **not** contain large model binaries. You need to download them and place them in the correct path.

### 2.1. Expected Folder Layout

From the project root:

```text
Semantic-segmentation/
  models/
    mask_rcnn_inception/
      class.names
      frozen_inference_graph.pb
      mask_rcnn_inception_v2_coco_2018_01_28.pbtxt
```

If the `models/` or `mask_rcnn_inception/` folders do not exist, create them manually.

### 2.2. Getting the Mask R-CNN Model

This project uses the TensorFlow Mask R-CNN model pre-trained on the COCO dataset:

- Model name: `mask_rcnn_inception_v2_coco_2018_01_28`

You can obtain the files in one of the following ways (pick one that suits you):

1. **From the official TensorFlow model zoo** (if still available for download on your system):
   - Download the Mask R-CNN `mask_rcnn_inception_v2_coco_2018_01_28` archive.
   - Extract it.
   - Copy the `frozen_inference_graph.pb` file into:
     - `models/mask_rcnn_inception/frozen_inference_graph.pb`

2. **From an existing copy / backup**:
   - If you already have `frozen_inference_graph.pb` and the corresponding `.pbtxt` config on your machine, copy them into:
     - `models/mask_rcnn_inception/frozen_inference_graph.pb`
     - `models/mask_rcnn_inception/mask_rcnn_inception_v2_coco_2018_01_28.pbtxt`

> Note: The `.pbtxt` file is the text graph / configuration for the model. Some repos distribute it alongside the `.pb` file; if not, you may need to export or download a compatible text graph file for OpenCV's DNN module.

### 2.3. `class.names` File

The `class.names` file should contain the list of COCO class names, one per line. A common example (shortened):

```text
background
person
bicycle
car
motorbike
...
```

If you don't already have this file:

1. Create a new text file named `class.names` in:
   - `models/mask_rcnn_inception/class.names`
2. Fill it with the COCO class labels expected by your code (typically the 80 COCO classes). If your code already has a list in Python somewhere, you can mirror that list here.

---

## 3. Running the App

### 3.1. Run the Backend / Script

Depending on how your code is written, you might:

- Run a script directly:
  ```bash
  python main.py
  ```

- Or run the Streamlit app:
  ```bash
  streamlit run streamlit_app.py
  ```

Check your existing code (imports and file paths) to confirm which entry point you want to use.

---

## 4. Troubleshooting Model Path Issues

- If you get errors like "file not found" or "cannot open model":
  - Confirm the folder structure exactly matches:
    - `models/mask_rcnn_inception/frozen_inference_graph.pb`
    - `models/mask_rcnn_inception/mask_rcnn_inception_v2_coco_2018_01_28.pbtxt`
    - `models/mask_rcnn_inception/class.names`
  - Make sure you are running Python from the project root (where `main.py` lives), so relative paths resolve correctly.

- If OpenCV DNN complains about unsupported layers or graph parsing:
  - Ensure your OpenCV version matches what you expect (e.g., `opencv-python` in `requirments.txt`).
  - Make sure the `.pb` and `.pbtxt` are from the same model version.

---

If you tell me how you currently load the model in your Python files (e.g., in `segmentation_service.py` or `util.py`), I can tailor this README further to exactly match your code's expectations.