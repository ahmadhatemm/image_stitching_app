import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from stitching import stitch_images


st.set_page_config(
    page_title="Image Stitching Studio",
    page_icon="🧩",
    layout="wide",
)

st.title("🧩 Image Stitching Studio")
st.write(
    "Upload two overlapping photographs and combine them into one panorama "
    "using SIFT feature detection, RANSAC alignment, and feather blending."
)

with st.sidebar:
    st.header("How it works")
    st.markdown(
        """
        1. Detect visual features in both images.
        2. Match corresponding features.
        3. Estimate alignment using RANSAC.
        4. Warp and blend the images.
        """
    )
    st.caption(
        "Tip: Use photographs of the same scene with a clear overlapping "
        "region. Keep the camera position and angle as consistent as possible."
    )

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Image A")
    uploaded_a = st.file_uploader(
        "Upload the first image",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_a",
    )

with col_b:
    st.subheader("Image B")
    uploaded_b = st.file_uploader(
        "Upload the second image",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_b",
    )


def uploaded_file_to_bgr(uploaded_file):
    """Decode an uploaded image safely and return an OpenCV BGR array."""
    raw_bytes = uploaded_file.getvalue()
    pil_image = Image.open(io.BytesIO(raw_bytes))
    pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    rgb_array = np.array(pil_image)
    return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)


if uploaded_a is not None and uploaded_b is not None:
    preview_a, preview_b = st.columns(2)

    with preview_a:
        st.image(uploaded_a, caption="Image A", use_container_width=True)

    with preview_b:
        st.image(uploaded_b, caption="Image B", use_container_width=True)

    st.divider()

    if st.button("✨ Stitch Images", type="primary", use_container_width=True):
        status = st.empty()
        progress = st.progress(0)

        stages = [
            "Detecting SIFT features...",
            "Matching image features...",
            "Estimating image alignment (RANSAC)...",
            "Calculating panorama dimensions...",
            "Warping the images...",
            "Balancing image brightness...",
            "Blending the panorama...",
            "Cropping empty borders...",
            "Stitching completed.",
        ]
        stage_lookup = {message: i for i, message in enumerate(stages)}

        def update_progress(message):
            status.info(message)
            if message in stage_lookup:
                progress.progress(
                    int((stage_lookup[message] + 1) / len(stages) * 100)
                )

        try:
            with st.spinner("Processing your images. Large images may take a little while..."):
                image_a = uploaded_file_to_bgr(uploaded_a)
                image_b = uploaded_file_to_bgr(uploaded_b)

                panorama, info = stitch_images(
                    image_a,
                    image_b,
                    progress_callback=update_progress,
                )

            progress.progress(100)
            status.success("Your panorama is ready!")

            st.subheader("Stitched Panorama")
            panorama_rgb = cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB)
            st.image(
                panorama_rgb,
                caption="Full-resolution stitched panorama",
                use_container_width=True,
            )

            # Encode the original full-resolution panorama for download.
            success, encoded = cv2.imencode(
                ".jpg",
                panorama,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )

            if not success:
                st.error("The panorama was created, but JPEG encoding failed.")
            else:
                st.download_button(
                    label="⬇️ Download Panorama (JPEG)",
                    data=encoded.tobytes(),
                    file_name="stitched_panorama.jpg",
                    mime="image/jpeg",
                    type="primary",
                    use_container_width=True,
                )

            with st.expander("Processing details"):
                st.write("**Input dimensions (width × height)**")
                st.write(f"Image A: {info['image_a_size']}")
                st.write(f"Image B: {info['image_b_size']}")

                st.write("**Feature matching**")
                st.write(f"Keypoints in A: {info['keypoints_a']:,}")
                st.write(f"Keypoints in B: {info['keypoints_b']:,}")
                st.write(f"Candidate pairs: {info['candidate_pairs']:,}")
                st.write(
                    "Good matches before limit: "
                    f"{info['good_matches_before_limit']:,}"
                )
                st.write(f"Matches used: {info['matches_used']:,}")

                st.write("**Alignment**")
                st.write(f"RANSAC inliers: {info['ransac_inliers']:,}")
                st.write(f"Inlier ratio: {info['inlier_ratio']:.3f}")
                st.write(
                    "Overlapping pixels: "
                    f"{info['overlapping_pixels']:,}"
                )

                st.write("**Output**")
                st.write(f"Panorama canvas: {info['panorama_canvas_size']}")
                st.write(f"Final dimensions: {info['output_size']}")

                if "brightness_gain_bgr" in info:
                    st.write(
                        "Brightness gain (B, G, R): "
                        f"{info['brightness_gain_bgr']}"
                    )

                if "alignment_warning" in info:
                    st.warning(info["alignment_warning"])

        except Exception as error:
            progress.empty()
            status.empty()
            st.error(f"Could not stitch these images: {error}")
            st.info(
                "Try two photographs of the same scene with more overlap, "
                "clear visual details, and less motion between shots."
            )

elif uploaded_a is not None or uploaded_b is not None:
    st.info("Please upload both images to start stitching.")
else:
    st.info("Upload two overlapping photographs to get started.")

st.divider()
st.caption("Image Stitching Studio • Built with Python, OpenCV, and Streamlit")
