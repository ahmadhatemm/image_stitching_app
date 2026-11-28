# ============================================================
# IMAGE STITCHING PIPELINE
# ============================================================

import cv2
import numpy as np
class PanoramaTooLargeError(Exception):
    """Raised when the calculated panorama exceeds the pixel limit."""
    pass

def resize_for_display(image, max_width=1200, max_height=900):
    """Resize an image for visualization while preserving its aspect ratio."""

    h, w = image.shape[:2]

    scale = min(max_width / w, max_height / h, 1.0)

    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)

        return cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

    return image.copy()

def resize_input_image(image, max_width=2000):
    """Resize input images while preserving aspect ratio."""

    h, w = image.shape[:2]

    if w <= max_width:
        return image.copy()

    scale = max_width / w

    new_width = int(w * scale)
    new_height = int(h * scale)

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


def stitch_once(
    image_a,
    image_b,
    max_matches=1500,
    ratio_threshold=0.75,
    ransac_threshold=5.0,
    max_panorama_pixels=12_000_000,
    sample_step=4,
    strip_height=100,
    progress_callback=None
):
    """
    Stitch two images and return:

        panorama: final cropped panorama
        info: numerical processing information
        steps: dictionary of intermediate visualizations
    """

    steps = {}
    info = {}

    def update_progress(message):
        if progress_callback:
            progress_callback(message)    # ========================================================
    # STEP 0: PREPARE IMAGES
    # ========================================================

    update_progress("Preparing images...")

    image_a = image_a.copy()
    image_b = image_b.copy()

    steps["original_a"] = image_a.copy()
    steps["original_b"] = image_b.copy()

    info["image_a_size"] = image_a.shape[:2]
    info["image_b_size"] = image_b.shape[:2]

        # ========================================================
        # STEP 1: SIFT FEATURE DETECTION
        # ========================================================

    update_progress("Detecting SIFT features...")

    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()

    keypoints_a, descriptors_a = sift.detectAndCompute(
        gray_a, None
    )

    keypoints_b, descriptors_b = sift.detectAndCompute(
        gray_b, None
    )
    if descriptors_a is None or descriptors_b is None:
        raise ValueError(
            "No usable features were detected in one or both images."
        )

    info["keypoints_a"] = len(keypoints_a)
    info["keypoints_b"] = len(keypoints_b)

    # Draw detected keypoints

    keypoint_image_a = cv2.drawKeypoints(
        image_a,
        keypoints_a,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    keypoint_image_b = cv2.drawKeypoints(
        image_b,
        keypoints_b,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    steps["keypoints_a"] = keypoint_image_a
    steps["keypoints_b"] = keypoint_image_b

    # ========================================================
    # STEP 2: FEATURE MATCHING
    # ========================================================

    update_progress("Matching features...")

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    raw_matches = matcher.knnMatch(
        descriptors_a,
        descriptors_b,
        k=2
    )

    good_matches = []

    for pair in raw_matches:

        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < ratio_threshold * n.distance:
            good_matches.append(m)

    info["candidate_matches"] = len(raw_matches)
    info["good_matches"] = len(good_matches)

    if len(good_matches) < 4:
        raise ValueError(
            "Not enough matching features. "
            "Try images with more overlapping areas."
        )

    # Sort matches by distance

    good_matches = sorted(
        good_matches,
        key=lambda match: match.distance
    )

    # Limit matches used for homography

    used_matches = good_matches[:max_matches]

    info["used_matches"] = len(used_matches)

    # Draw a limited number of matches for visualization

    visual_matches = used_matches[:100]

    display_a = resize_for_display(image_a, 1000, 800)
    display_b = resize_for_display(image_b, 1000, 800)

    # Scale keypoint coordinates to match the visualization images

    scale_a = display_a.shape[1] / image_a.shape[1]
    scale_b = display_b.shape[1] / image_b.shape[1]

    display_keypoints_a = [
        cv2.KeyPoint(
            kp.pt[0] * scale_a,
            kp.pt[1] * scale_a,
            kp.size * scale_a,
            kp.angle,
            kp.response,
            kp.octave,
            kp.class_id
        )
        for kp in keypoints_a
    ]

    display_keypoints_b = [
        cv2.KeyPoint(
            kp.pt[0] * scale_b,
            kp.pt[1] * scale_b,
            kp.size * scale_b,
            kp.angle,
            kp.response,
            kp.octave,
            kp.class_id
        )
        for kp in keypoints_b
    ]

    matches_visualization = cv2.drawMatches(
        display_a,
        display_keypoints_a,
        display_b,
        display_keypoints_b,
        visual_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    steps["matches"] = matches_visualization

    # ========================================================
    # STEP 3: HOMOGRAPHY AND RANSAC ALIGNMENT
    # ========================================================

    update_progress("Estimating homography and alignment...")

    # Homography maps points from B to A

    points_a = np.float32([
        keypoints_a[m.queryIdx].pt
        for m in used_matches
    ]).reshape(-1, 1, 2)

    points_b = np.float32([
        keypoints_b[m.trainIdx].pt
        for m in used_matches
    ]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(
        points_b,
        points_a,
        cv2.RANSAC,
        ransac_threshold,
        maxIters=2000,
        confidence=0.995
    )

    if H is None or inlier_mask is None:
        raise ValueError(
            "Homography estimation failed. "
            "Try different images with more overlap."
        )

    inlier_mask = inlier_mask.ravel().astype(bool)

    inlier_matches = [
        match
        for match, is_inlier in zip(
            used_matches, inlier_mask
        )
        if is_inlier
    ]

    outlier_matches = [
        match
        for match, is_inlier in zip(
            used_matches, inlier_mask
        )
        if not is_inlier
    ]

    info["inliers"] = int(np.sum(inlier_mask))
    info["outliers"] = int(np.sum(~inlier_mask))
    info["inlier_ratio"] = (
        info["inliers"] / len(used_matches)
    )
    info["homography"] = H.tolist()

    # Inlier/outlier visualization

    inlier_visualization = cv2.drawMatches(
        display_a,
        display_keypoints_a,
        display_b,
        display_keypoints_b,
        inlier_matches[:100],
        None,
        matchColor=(0, 255, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    outlier_visualization = cv2.drawMatches(
        display_a,
        display_keypoints_a,
        display_b,
        display_keypoints_b,
        outlier_matches[:100],
        None,
        matchColor=(0, 0, 255),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    steps["inliers"] = inlier_visualization
    steps["outliers"] = outlier_visualization

    # ========================================================
    # STEP 4: CALCULATE COMMON PANORAMA CANVAS
    # ========================================================

    update_progress("Calculating panorama canvas...")

    h_a, w_a = image_a.shape[:2]
    h_b, w_b = image_b.shape[:2]

    corners_a = np.float32([
        [0, 0],
        [w_a, 0],
        [w_a, h_a],
        [0, h_a]
    ]).reshape(-1, 1, 2)

    corners_b = np.float32([
        [0, 0],
        [w_b, 0],
        [w_b, h_b],
        [0, h_b]
    ]).reshape(-1, 1, 2)

    transformed_corners_b = cv2.perspectiveTransform(
        corners_b,
        H
    )

    all_corners = np.concatenate(
        [corners_a, transformed_corners_b],
        axis=0
    )

    min_x, min_y = np.floor(
        all_corners.min(axis=0).ravel()
    ).astype(int)

    max_x, max_y = np.ceil(
        all_corners.max(axis=0).ravel()
    ).astype(int)

    canvas_width = int(max_x - min_x)
    canvas_height = int(max_y - min_y)

    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("Invalid panorama canvas dimensions.")

    total_pixels = canvas_width * canvas_height

    info["canvas_width"] = canvas_width
    info["canvas_height"] = canvas_height
    info["canvas_pixels"] = total_pixels

    if total_pixels > max_panorama_pixels:
        raise PanoramaTooLargeError(
            f"Panorama canvas is too large: "
            f"{canvas_width} x {canvas_height} "
            f"({total_pixels:,} pixels). "
            f"Limit is {max_panorama_pixels:,} pixels."
        )

    # Translation matrix to shift negative coordinates

    translation = np.array([
        [1, 0, -min_x],
        [0, 1, -min_y],
        [0, 0, 1]
    ], dtype=np.float64)

    H_translated = translation @ H

    # ========================================================
    # STEP 5: PERSPECTIVE WARPING
    # ========================================================

    update_progress("Warping images onto panorama canvas...")

    warped_a = cv2.warpPerspective(
        image_a,
        translation,
        (canvas_width, canvas_height)
    )

    warped_b = cv2.warpPerspective(
        image_b,
        H_translated,
        (canvas_width, canvas_height)
    )

    mask_a = cv2.warpPerspective(
        np.ones((h_a, w_a), dtype=np.uint8),
        translation,
        (canvas_width, canvas_height)
    )

    mask_b = cv2.warpPerspective(
        np.ones((h_b, w_b), dtype=np.uint8),
        H_translated,
        (canvas_width, canvas_height)
    )

    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    steps["warped_a"] = warped_a.copy()
    steps["warped_b"] = warped_b.copy()

    # ========================================================
    # STEP 6: ALIGNMENT OVERLAY
    # ========================================================

    update_progress("Creating alignment visualization...")

    overlap_mask = mask_a & mask_b

    alignment_overlay = warped_a.copy()

    alignment_overlay[overlap_mask] = (
        0.5 * warped_a[overlap_mask].astype(np.float32)
        + 0.5 * warped_b[overlap_mask].astype(np.float32)
    ).astype(np.uint8)

    # Show areas where only B exists

    only_b = mask_b & ~mask_a

    alignment_overlay[only_b] = warped_b[only_b]

    steps["alignment"] = alignment_overlay

    info["overlap_pixels"] = int(
        np.sum(overlap_mask)
    )

    # ========================================================
    # STEP 7: BRIGHTNESS COMPENSATION
    # ========================================================

    update_progress("Compensating brightness...")

    if np.any(overlap_mask):

        # Sample the overlap to avoid excessive memory use

        sampled_mask = overlap_mask[
            ::sample_step, ::sample_step
        ]

        sampled_a = warped_a[
            ::sample_step, ::sample_step
        ][sampled_mask]

        sampled_b = warped_b[
            ::sample_step, ::sample_step
        ][sampled_mask]

        gains = []

        for channel in range(3):

            values_a = sampled_a[:, channel]
            values_b = sampled_b[:, channel]

            valid = (
                (values_a > 5)
                & (values_b > 5)
            )

            if np.any(valid):

                median_a = np.median(
                    values_a[valid]
                )

                median_b = np.median(
                    values_b[valid]
                )

                gain = median_a / max(
                    median_b, 1.0
                )

                gain = float(np.clip(
                    gain, 0.5, 2.0
                ))

            else:
                gain = 1.0

            gains.append(gain)

        del sampled_a, sampled_b, sampled_mask

    else:
        gains = [1.0, 1.0, 1.0]

    info["brightness_gains"] = gains

    # Apply gain channel by channel

    adjusted_b = np.empty_like(warped_b)

    for channel in range(3):

        adjusted_b[:, :, channel] = cv2.convertScaleAbs(
            warped_b[:, :, channel],
            alpha=gains[channel]
        )

    steps["brightness_adjusted_b"] = adjusted_b.copy()

    # ========================================================
    # STEP 8: FEATHER BLENDING
    # ========================================================

    update_progress("Calculating feather blending...")

    # Distance transforms measure distance from the image edges

    distance_a = cv2.distanceTransform(
        mask_a.astype(np.uint8),
        cv2.DIST_L2,
        3
    )

    distance_b = cv2.distanceTransform(
        mask_b.astype(np.uint8),
        cv2.DIST_L2,
        3
    )

    # Allocate final blend image

    blended = np.zeros_like(warped_a)

    # Blend using horizontal strips to reduce memory usage

    for start_y in range(0, canvas_height, strip_height):

        end_y = min(
            start_y + strip_height,
            canvas_height
        )

        strip_a = warped_a[start_y:end_y]
        strip_b = adjusted_b[start_y:end_y]

        strip_mask_a = mask_a[start_y:end_y]
        strip_mask_b = mask_b[start_y:end_y]

        dist_a = distance_a[start_y:end_y]
        dist_b = distance_b[start_y:end_y]

        weights_a = dist_a.astype(np.float32)
        weights_b = dist_b.astype(np.float32)

        total_weights = weights_a + weights_b

        total_weights[total_weights == 0] = 1

        weights_a = weights_a / total_weights
        weights_b = weights_b / total_weights

        # Only A exists

        only_a = strip_mask_a & ~strip_mask_b

        # Only B exists

        only_b = strip_mask_b & ~strip_mask_a

        # Both images exist

        both = strip_mask_a & strip_mask_b

        result = np.zeros_like(strip_a)

        result[only_a] = strip_a[only_a]
        result[only_b] = strip_b[only_b]

        # Feather blending in overlap

        if np.any(both):

            wa = weights_a[both][:, None]
            wb = weights_b[both][:, None]

            result[both] = (
                strip_a[both].astype(np.float32) * wa
                + strip_b[both].astype(np.float32) * wb
            ).astype(np.uint8)

        blended[start_y:end_y] = result

    steps["blended"] = blended.copy()

    # ========================================================
    # STEP 9: FINAL CROPPING
    # ========================================================

    update_progress("Cropping final panorama...")

    valid_mask = mask_a | mask_b

    rows = np.any(valid_mask, axis=1)
    cols = np.any(valid_mask, axis=0)

    if not np.any(rows) or not np.any(cols):
        raise ValueError(
            "Could not find valid panorama content."
        )

    y_indices = np.where(rows)[0]
    x_indices = np.where(cols)[0]

    y_min = y_indices[0]
    y_max = y_indices[-1] + 1

    x_min = x_indices[0]
    x_max = x_indices[-1] + 1

    panorama = blended[
        y_min:y_max,
        x_min:x_max
    ].copy()

    steps["panorama"] = panorama.copy()

    info["final_width"] = panorama.shape[1]
    info["final_height"] = panorama.shape[0]

    info["homography_translated"] = (
        H_translated.tolist()
    )

    # ========================================================
    # CLEANUP
    # ========================================================

    update_progress("Processing completed.")

    del gray_a, gray_b
    del descriptors_a, descriptors_b
    del raw_matches
    del points_a, points_b
    del overlap_mask, valid_mask
    del distance_a, distance_b
    del mask_a, mask_b

    return panorama, info, steps
# ============================================================
# AUTOMATIC RESOLUTION AND RETRY CONTROLLER
# ============================================================

def stitch_images(
    image_a,
    image_b,
    max_matches=1500,
    ratio_threshold=0.75,
    ransac_threshold=5.0,
    max_panorama_pixels=12_000_000,
    sample_step=4,
    strip_height=100,
    progress_callback=None
):
    """
    Automatically retries stitching at progressively smaller
    image resolutions if the panorama exceeds the pixel limit.
    """

    original_size_a = image_a.shape[:2]
    original_size_b = image_b.shape[:2]

    # Full resolution first, then progressively smaller.
    scales = [1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.20]

    last_error = None

    for attempt, scale in enumerate(scales, start=1):

        if progress_callback:
            progress_callback(
                f"Stitching attempt {attempt}/{len(scales)} "
                f"at {scale * 100:.0f}% resolution..."
            )

        # Always resize from the original images,
        # never from an already reduced image.
        if scale == 1.0:
            current_a = image_a.copy()
            current_b = image_b.copy()

        else:
            def resize_image(image):
                h, w = image.shape[:2]

                new_w = max(1, int(w * scale))
                new_h = max(1, int(h * scale))

                return cv2.resize(
                    image,
                    (new_w, new_h),
                    interpolation=cv2.INTER_AREA
                )

            current_a = resize_image(image_a)
            current_b = resize_image(image_b)

        try:

            panorama, info, steps = _stitch_once(
                current_a,
                current_b,
                max_matches=max_matches,
                ratio_threshold=ratio_threshold,
                ransac_threshold=ransac_threshold,
                max_panorama_pixels=max_panorama_pixels,
                sample_step=sample_step,
                strip_height=strip_height,
                progress_callback=progress_callback
            )

            # Record automatic resizing information.
            info["original_size_a"] = original_size_a
            info["original_size_b"] = original_size_b

            info["processed_size_a"] = current_a.shape[:2]
            info["processed_size_b"] = current_b.shape[:2]

            info["processing_scale"] = scale
            info["processing_attempt"] = attempt

            info["automatic_resize_used"] = scale < 1.0

            if progress_callback:
                progress_callback(
                    f"Successfully stitched images at "
                    f"{scale * 100:.0f}% resolution."
                )

            return panorama, info, steps

        except PanoramaTooLargeError as error:

            last_error = error

            if progress_callback:
                progress_callback(
                    f"Panorama too large at {scale * 100:.0f}%. "
                    "Trying a smaller resolution..."
                )

            del current_a, current_b

    raise ValueError(
        "Could not create a panorama within the processing limit "
        "even after automatic resizing. "
        f"Last error: {last_error}"
    )