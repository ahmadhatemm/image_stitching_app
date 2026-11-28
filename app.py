# ============================================================
# IMAGE STITCHING STUDIO - STREAMLIT APPLICATION
# ============================================================

import streamlit as st
import cv2
import numpy as np

from PIL import Image, ImageOps
from io import BytesIO

from stitching import stitch_images


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Image Stitching Studio",
    page_icon="🖼️",
    layout="wide"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def convert_upload_to_cv2(uploaded_file):
    """
    Read uploaded image, correct EXIF orientation,
    and convert it to OpenCV BGR format.
    """

    image = Image.open(uploaded_file)

    image = ImageOps.exif_transpose(image)

    image = image.convert("RGB")

    image_array = np.array(image)

    image_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    return image_bgr


def display_image(image, caption=None):
    """Display a BGR OpenCV image using Streamlit."""

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        image_rgb,
        caption=caption,
        use_container_width=True
    )


def format_dimensions(shape):
    """Format image dimensions."""

    height, width = shape[:2]

    return f"{width} x {height}"


def create_download_image(image):
    """Encode the final panorama as JPEG."""

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(image_rgb)

    buffer = BytesIO()

    pil_image.save(
        buffer,
        format="JPEG",
        quality=95
    )

    return buffer.getvalue()


# ============================================================
# HEADER
# ============================================================

st.title("🖼️ Image Stitching Studio")

st.markdown(
    """
    Upload two overlapping images and explore the entire
    computer vision stitching pipeline.

    Each stage displays its actual processing result,
    from feature detection to the final panorama.
    """
)

st.divider()


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.header("Step 0 — Upload Images")

col_a, col_b = st.columns(2)

with col_a:

    uploaded_a = st.file_uploader(
        "Upload Image A",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_a"
    )

with col_b:

    uploaded_b = st.file_uploader(
        "Upload Image B",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_b"
    )


# ============================================================
# DISPLAY ORIGINAL IMAGES
# ============================================================

if uploaded_a is not None and uploaded_b is not None:

    image_a = convert_upload_to_cv2(
        uploaded_a
    )

    image_b = convert_upload_to_cv2(
        uploaded_b
    )

    col_a, col_b = st.columns(2)

    with col_a:

        st.subheader("Image A")

        display_image(
            image_a,
            "Original Image A"
        )

        st.caption(
            f"Dimensions: {format_dimensions(image_a.shape)}"
        )

    with col_b:

        st.subheader("Image B")

        display_image(
            image_b,
            "Original Image B"
        )

        st.caption(
            f"Dimensions: {format_dimensions(image_b.shape)}"
        )

    st.divider()

    # ========================================================
    # STITCH BUTTON
    # ========================================================

    if st.button(
        "🚀 Start Stitching Pipeline",
        type="primary",
        use_container_width=True
    ):

        # Clear previous result

        st.session_state.pop(
            "stitch_result",
            None
        )

        progress_placeholder = st.empty()

        status_placeholder = st.empty()

        progress_messages = []

        def progress_callback(message):

            progress_messages.append(message)

            status_placeholder.info(
                f"🔄 {message}"
            )

        try:

            with st.spinner(
                "Processing your images..."
            ):

                panorama, info, steps = stitch_images(
                    image_a,
                    image_b,
                    progress_callback=progress_callback
                )

            # Save processing results in session state

            st.session_state["stitch_result"] = {
                "panorama": panorama,
                "info": info,
                "steps": steps
            }

            status_placeholder.success(
                "✅ Pipeline completed successfully!"
            )

        except Exception as error:

            status_placeholder.error(
                f"❌ Processing failed: {error}"
            )

            st.stop()


# ============================================================
# DISPLAY PIPELINE RESULTS
# ============================================================

if "stitch_result" in st.session_state:

    result = st.session_state["stitch_result"]

    steps = result["steps"]

    info = result["info"]

    panorama = result["panorama"]

    st.divider()

    st.header("Complete Stitching Pipeline")

    st.success(
        "The processing pipeline has completed. "
        "Explore each stage below."
    )

    # ========================================================
    # STEP 1: FEATURE DETECTION
    # ========================================================

    st.header("Step 1 — SIFT Feature Detection")

    st.markdown(
        """
        SIFT identifies distinctive visual features such as
        corners, edges, textures, and local structures.

        These features help identify corresponding locations
        between the two images.
        """
    )

    metric_col_a, metric_col_b = st.columns(2)

    with metric_col_a:

        st.metric(
            "Features in Image A",
            f"{info['keypoints_a']:,}"
        )

    with metric_col_b:

        st.metric(
            "Features in Image B",
            f"{info['keypoints_b']:,}"
        )

    col_a, col_b = st.columns(2)

    with col_a:

        st.subheader("Image A — Detected Features")

        display_image(
            steps["keypoints_a"]
        )

    with col_b:

        st.subheader("Image B — Detected Features")

        display_image(
            steps["keypoints_b"]
        )

    st.divider()

    # ========================================================
    # STEP 2: FEATURE MATCHING
    # ========================================================

    st.header("Step 2 — Feature Matching")

    st.markdown(
        """
        The Brute-Force matcher compares SIFT descriptors
        between the two images.

        The Lowe ratio test removes ambiguous matches.
        The remaining matches are used to estimate the
        geometric relationship between the images.
        """
    )

    col_a, col_b, col_c = st.columns(3)

    with col_a:

        st.metric(
            "Candidate Match Pairs",
            f"{info['candidate_matches']:,}"
        )

    with col_b:

        st.metric(
            "Good Matches",
            f"{info['good_matches']:,}"
        )

    with col_c:

        st.metric(
            "Matches Used",
            f"{info['used_matches']:,}"
        )

    st.subheader("Matching Visualization")

    display_image(
        steps["matches"],
        "Corresponding feature points between Image A and Image B"
    )

    st.caption(
        "Lines connect matched feature points. "
        "The visualization is limited to selected matches "
        "for readability."
    )

    st.divider()

    # ========================================================
    # STEP 3: RANSAC
    # ========================================================

    st.header("Step 3 — RANSAC Geometric Verification")

    st.markdown(
        """
        RANSAC estimates a homography using matched points.

        It separates geometrically consistent matches
        (inliers) from inconsistent matches (outliers).
        """
    )

    col_a, col_b, col_c = st.columns(3)

    with col_a:

        st.metric(
            "Inliers",
            f"{info['inliers']:,}"
        )

    with col_b:

        st.metric(
            "Outliers",
            f"{info['outliers']:,}"
        )

    with col_c:

        st.metric(
            "Inlier Ratio",
            f"{info['inlier_ratio']:.2%}"
        )

    st.subheader("Geometrically Valid Matches")

    display_image(
        steps["inliers"],
        "RANSAC inlier matches"
    )

    st.subheader("Rejected Matches")

    display_image(
        steps["outliers"],
        "RANSAC outlier matches"
    )

    st.divider()

    # ========================================================
    # STEP 4: ALIGNMENT
    # ========================================================

    st.header("Step 4 — Image Alignment")

    st.markdown(
        """
        The homography matrix describes the perspective
        transformation required to map Image B into
        Image A's coordinate system.

        This overlay allows you to visually inspect
        the alignment of the overlapping regions.
        """
    )

    st.subheader("Aligned Overlay")

    display_image(
        steps["alignment"],
        "Alignment overlay: overlapping areas are blended for inspection"
    )

    st.subheader("Homography Matrix")

    st.code(
        np.array(info["homography"]),
        language="text"
    )

    st.divider()

    # ========================================================
    # STEP 5: PERSPECTIVE WARPING
    # ========================================================

    st.header("Step 5 — Perspective Warping")

    st.markdown(
        """
        Both images are projected onto a common canvas.

        Image A is translated to the canvas, while Image B
        is transformed using the homography matrix.
        """
    )

    col_a, col_b = st.columns(2)

    with col_a:

        st.subheader("Warped Image A")

        display_image(
            steps["warped_a"]
        )

    with col_b:

        st.subheader("Warped Image B")

        display_image(
            steps["warped_b"]
        )

    st.info(
        f"Common canvas dimensions: "
        f"{info['canvas_width']} x "
        f"{info['canvas_height']} pixels"
    )

    st.divider()

    # ========================================================
    # STEP 6: BRIGHTNESS COMPENSATION
    # ========================================================

    st.header("Step 6 — Brightness Compensation")

    st.markdown(
        """
        The overlapping regions are sampled to estimate
        channel-wise brightness differences.

        Image B is adjusted to make its brightness more
        consistent with Image A.
        """
    )

    col_a, col_b, col_c = st.columns(3)

    with col_a:

        st.metric(
            "Blue Channel Gain",
            f"{info['brightness_gains'][0]:.3f}"
        )

    with col_b:

        st.metric(
            "Green Channel Gain",
            f"{info['brightness_gains'][1]:.3f}"
        )

    with col_c:

        st.metric(
            "Red Channel Gain",
            f"{info['brightness_gains'][2]:.3f}"
        )

    st.subheader("Brightness-Adjusted Image B")

    display_image(
        steps["brightness_adjusted_b"],
        "Image B after brightness compensation"
    )

    st.divider()

    # ========================================================
    # STEP 7: FEATHER BLENDING
    # ========================================================

    st.header("Step 7 — Feather Blending")

    st.markdown(
        """
        Distance transforms calculate the distance of each
        pixel from the image boundaries.

        These distances are used to calculate blending weights.
        Pixels farther from an image boundary receive greater
        weight, while overlapping regions are smoothly combined.
        """
    )

    st.subheader("Blended Panorama")

    display_image(
        steps["blended"],
        "Panorama after feather blending"
    )

    st.divider()

    # ========================================================
    # STEP 8: FINAL CROPPING
    # ========================================================

    st.header("Step 8 — Final Cropping")

    st.markdown(
        """
        Empty regions around the panorama are removed
        by cropping to the bounding rectangle containing
        valid image pixels.
        """
    )

    col_a, col_b = st.columns(2)

    with col_a:

        st.metric(
            "Final Width",
            f"{info['final_width']:,} pixels"
        )

    with col_b:

        st.metric(
            "Final Height",
            f"{info['final_height']:,} pixels"
        )

    st.subheader("Final Panorama")

    display_image(
        panorama,
        "Final cropped panorama"
    )

    # ========================================================
    # DOWNLOAD
    # ========================================================

    panorama_bytes = create_download_image(
        panorama
    )

    st.download_button(
        label="⬇️ Download Final Panorama",
        data=panorama_bytes,
        file_name="stitched_panorama.jpg",
        mime="image/jpeg",
        type="primary",
        use_container_width=True
    )

    st.divider()

    # ========================================================
    # SUMMARY
    # ========================================================

    st.header("Pipeline Summary")

    st.markdown(
        f"""
        | Processing stage | Result |
        |---|---:|
        | Features in Image A | {info['keypoints_a']:,} |
        | Features in Image B | {info['keypoints_b']:,} |
        | Good matches | {info['good_matches']:,} |
        | Matches used | {info['used_matches']:,} |
        | RANSAC inliers | {info['inliers']:,} |
        | RANSAC outliers | {info['outliers']:,} |
        | Inlier ratio | {info['inlier_ratio']:.2%} |
        | Overlap pixels | {info['overlap_pixels']:,} |
        | Final width | {info['final_width']:,} |
        | Final height | {info['final_height']:,} |
        """
    )

else:

    st.info(
        "Upload both images and click "
        "'Start Stitching Pipeline' to begin."
    )
