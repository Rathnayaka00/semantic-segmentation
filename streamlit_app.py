import base64
from io import BytesIO
from pathlib import Path
from typing import Optional

import requests
import streamlit as st
from PIL import Image


st.set_page_config(page_title="Semantic Segmentation Demo", layout="wide")

st.title("Semantic Segmentation (Mask R-CNN)")
st.markdown("Upload an image or pick a sample, then view original, mask, and overlay side by side.")

BASE_DIR = Path(__file__).resolve().parent
BACKEND_URL = "http://localhost:8000/segment"
SAMPLES = {
    "Bus": BASE_DIR / "bus.jpg",
    "Cat": BASE_DIR / "cat.png",
    "Cat & Dog": BASE_DIR / "cat_and_dog.png",
}


def _decode_image(b64_str: str) -> Image.Image:
    return Image.open(BytesIO(base64.b64decode(b64_str)))


def _image_to_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _load_sample(name: str) -> Optional[bytes]:
    path = SAMPLES.get(name)
    if not path or not path.exists():
        return None
    img = Image.open(path).convert("RGB")
    return _image_to_bytes(img)


with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Detection threshold", 0.1, 0.9, 0.5, 0.05)
    selected_sample = st.selectbox("Or choose a sample", ["None"] + list(SAMPLES.keys()))
    run_clicked = st.button("Run segmentation", use_container_width=True)


upload_section = st.container()
uploaded_file = upload_section.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
upload_section.markdown("#### Instructions")
upload_section.write("- Use PNG or JPG\n- Keep images under ~5MB\n- Adjust threshold if masks look noisy")


def get_payload() -> Optional[tuple[str, bytes, str]]:
    if uploaded_file:
        return uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "image/png"
    if selected_sample != "None":
        sample_bytes = _load_sample(selected_sample)
        if sample_bytes:
            return f"{selected_sample}.png", sample_bytes, "image/png"
    return None


if run_clicked:
    payload = get_payload()
    if not payload:
        st.error("Please upload an image or choose a sample.")
    else:
        filename, file_bytes, mime = payload
        files = {"file": (filename, file_bytes, mime)}
        try:
            with st.spinner("Running segmentation..."):
                resp = requests.post(BACKEND_URL, files=files, params={"detection_threshold": threshold}, timeout=60)
            if resp.status_code != 200:
                st.error(f"Backend error: {resp.status_code} - {resp.text}")
            else:
                data = resp.json()
                original = _decode_image(data["original"])
                mask = _decode_image(data["mask"])
                overlay = _decode_image(data["overlay"])

                st.success(f"Detections: {data.get('detections', 0)} | Resolution: {data.get('width')}x{data.get('height')}")
                st.divider()
                c1, c2, c3 = st.columns(3)
                c1.image(original, caption="Original", use_container_width=True)
                c2.image(mask, caption="Color Mask", use_container_width=True)
                c3.image(overlay, caption="Overlay", use_container_width=True)

                with st.expander("Download results"):
                    st.download_button("Original", _image_to_bytes(original), file_name="original.png", mime="image/png")
                    st.download_button("Mask", _image_to_bytes(mask), file_name="mask.png", mime="image/png")
                    st.download_button("Overlay", _image_to_bytes(overlay), file_name="overlay.png", mime="image/png")
        except Exception as exc:
            st.error(f"Failed to run inference: {exc}")

