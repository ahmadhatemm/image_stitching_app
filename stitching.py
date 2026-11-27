"""
Core image-stitching pipeline.

Input images must be OpenCV BGR uint8 images.
The function returns a full-resolution BGR panorama plus diagnostics.
"""

import gc
import cv2
import numpy as np


def _notify(callback, message):
    """Send a progress message to the UI, if a callback was provided."""
    if callback is not None:
        callback(message)


def stitch_images(
    image_a,
    image_b,
    max_matches=1500,
    ratio_threshold=0.75,
    ransac_threshold=5.0,
    max_panorama_pixels=12_000_000,
    sample_step=4,
    strip_height=100,
    progress_callback=None,
):
    """
    Stitch Image B onto Image A using SIFT, feature matching, RANSAC,
    projective warping, brightness compensation, and feather blending.

    Parameters
    ----------
    image_a, image_b : numpy.ndarray
        Color images in BGR format, normally uint8.
    max_matches : int
        Maximum number of Lowe-ratio-test matches used by RANSAC.
    ratio_threshold : float
        Lowe's ratio-test threshold.
    ransac_threshold : float
        RANSAC reprojection threshold in pixels.
    max_panorama_pixels : int
        Safety limit for the panorama canvas.
    sample_step : int
        Sample spacing for brightness estimation.
    strip_height : int
        Number of panorama rows blended at a time.
    progress_callback : callable or None
        Optional function receiving short progress messages.

    Returns
    -------
    panorama : numpy.ndarray
        Full-resolution stitched panorama in BGR format.
    info : dict
        Diagnostics about keypoints, matches, homography, and output size.
    """

    # ------------------------------
    # 0. Validate input images
    # ------------------------------
    if image_a is None or image_b is None:
        raise ValueError("Please provide two valid images.")

    if not isinstance(image_a, np.ndarray) or not isinstance(image_b, np.ndarray):
        raise TypeError("Both inputs must be NumPy image arrays.")

    if image_a.ndim != 3 or image_b.ndim != 3:
        raise ValueError("Both images must be color images.")

    if image_a.shape[2] != 3 or image_b.shape[2] != 3:
        raise ValueError("Both images must have three color channels.")

    if image_a.dtype != np.uint8 or image_b.dtype != np.uint8:
        raise ValueError("Images must use 8-bit color values (uint8).")

    if min(image_a.shape[:2]) < 10 or min(image_b.shape[:2]) < 10:
        raise ValueError("One of the images is too small to stitch reliably.")

    info = {
        "image_a_size": (int(image_a.shape[1]), int(image_a.shape[0])),
        "image_b_size": (int(image_b.shape[1]), int(image_b.shape[0])),
    }

    # ------------------------------
    # 1. SIFT feature detection
    # ------------------------------
    _notify(progress_callback, "Detecting SIFT features...")

    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=0)
    keypoints_a, descriptors_a = sift.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = sift.detectAndCompute(gray_b, None)

    info["keypoints_a"] = len(keypoints_a)
    info["keypoints_b"] = len(keypoints_b)

    if descriptors_a is None or descriptors_b is None:
        raise ValueError(
            "SIFT could not find enough features. Try clearer images "
            "with more texture and overlap."
        )

    if len(keypoints_a) < 4 or len(keypoints_b) < 4:
        raise ValueError("Not enough keypoints were detected in the images.")

    # ------------------------------
    # 2. Feature matching
    # ------------------------------
    _notify(progress_callback, "Matching image features...")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    candidate_pairs = matcher.knnMatch(descriptors_a, descriptors_b, k=2)

    good_matches = []
    for pair in candidate_pairs:
        if len(pair) >= 2:
            best, second = pair
            if best.distance < ratio_threshold * second.distance:
                good_matches.append(best)

    info["candidate_pairs"] = len(candidate_pairs)
    info["good_matches_before_limit"] = len(good_matches)

    good_matches.sort(key=lambda match: match.distance)
    good_matches = good_matches[:max_matches]
    info["matches_used"] = len(good_matches)

    if len(good_matches) < 4:
        raise ValueError(
            "Fewer than four reliable feature matches were found. "
            "Try images with more shared visual content."
        )

    # ------------------------------
    # 3. Homography estimation
    # ------------------------------
    _notify(progress_callback, "Estimating image alignment (RANSAC)...")

    points_a = np.float32(
        [keypoints_a[m.queryIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    points_b = np.float32(
        [keypoints_b[m.trainIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        points_b,
        points_a,
        cv2.RANSAC,
        ransac_threshold,
        maxIters=2000,
        confidence=0.995,
    )

    if homography is None or inlier_mask is None:
        raise ValueError(
            "Homography estimation failed. The images may not overlap "
            "enough or may not show the same scene."
        )

    inlier_count = int(inlier_mask.sum())
    inlier_ratio = inlier_count / len(good_matches)

    info["ransac_inliers"] = inlier_count
    info["inlier_ratio"] = float(inlier_ratio)
    info["homography"] = homography.tolist()

    # A very low ratio is a warning, not an automatic failure.
    if inlier_ratio < 0.10:
        info["alignment_warning"] = (
            "The inlier ratio is low. The panorama may be misaligned."
        )

    # Feature data is no longer needed after estimating H.
    del gray_a, gray_b, descriptors_a, descriptors_b
    del keypoints_a, keypoints_b, candidate_pairs
    del good_matches, points_a, points_b, inlier_mask
    gc.collect()

    # ------------------------------
    # 4. Calculate panorama canvas
    # ------------------------------
    _notify(progress_callback, "Calculating panorama dimensions...")

    h_a, w_a = image_a.shape[:2]
    h_b, w_b = image_b.shape[:2]

    corners_a = np.float32([
        [0, 0], [w_a, 0], [w_a, h_a], [0, h_a]
    ]).reshape(-1, 1, 2)

    corners_b = np.float32([
        [0, 0], [w_b, 0], [w_b, h_b], [0, h_b]
    ]).reshape(-1, 1, 2)

    transformed_corners_b = cv2.perspectiveTransform(corners_b, homography)
    all_corners = np.concatenate((corners_a, transformed_corners_b), axis=0)

    min_x = int(np.floor(all_corners[:, 0, 0].min()))
    min_y = int(np.floor(all_corners[:, 0, 1].min()))
    max_x = int(np.ceil(all_corners[:, 0, 0].max()))
    max_y = int(np.ceil(all_corners[:, 0, 1].max()))

    panorama_width = max_x - min_x
    panorama_height = max_y - min_y

    if panorama_width <= 0 or panorama_height <= 0:
        raise ValueError("The estimated panorama dimensions are invalid.")

    panorama_pixels = panorama_width * panorama_height

    info["panorama_canvas_size"] = (panorama_width, panorama_height)
    info["panorama_canvas_pixels"] = int(panorama_pixels)

    if panorama_pixels > max_panorama_pixels:
        raise ValueError(
            f"The estimated panorama is {panorama_width} × {panorama_height} "
            f"({panorama_pixels:,} pixels), exceeding the safety limit of "
            f"{max_panorama_pixels:,} pixels. Use smaller images or adjust "
            "the panorama memory limit."
        )

    if panorama_width > 12000 or panorama_height > 12000:
        raise ValueError(
            "The estimated panorama is unusually wide or tall. "
            "The estimated alignment may be incorrect."
        )

    translation = np.array([
        [1, 0, -min_x],
        [0, 1, -min_y],
        [0, 0, 1],
    ], dtype=np.float64)

    # ------------------------------
    # 5. Warp both images and masks
    # ------------------------------
    _notify(progress_callback, "Warping the images...")

    output_size = (panorama_width, panorama_height)

    warped_a = cv2.warpPerspective(image_a, translation, output_size)
    warped_b = cv2.warpPerspective(
        image_b, translation @ homography, output_size
    )

    mask_a = cv2.warpPerspective(
        np.ones((h_a, w_a), dtype=np.uint8),
        translation,
        output_size,
    )
    mask_b = cv2.warpPerspective(
        np.ones((h_b, w_b), dtype=np.uint8),
        translation @ homography,
        output_size,
    )

    mask_a = (mask_a > 0).astype(np.uint8)
    mask_b = (mask_b > 0).astype(np.uint8)

    # ------------------------------
    # 6. Brightness compensation
    # ------------------------------
    _notify(progress_callback, "Balancing image brightness...")

    overlap = (mask_a == 1) & (mask_b == 1)
    overlap_count = int(np.count_nonzero(overlap))
    info["overlapping_pixels"] = overlap_count

    if overlap_count > 0:
        sample_mask = overlap[::sample_step, ::sample_step]
        sample_a = warped_a[::sample_step, ::sample_step]
        sample_b = warped_b[::sample_step, ::sample_step]

        gains = []
        for channel in range(3):
            values_a = sample_a[:, :, channel][sample_mask]
            values_b = sample_b[:, :, channel][sample_mask]

            median_a = np.median(values_a) if values_a.size else 0
            median_b = np.median(values_b) if values_b.size else 0

            channel_gain = median_a / (median_b + 1e-6)
            channel_gain = float(np.clip(channel_gain, 0.5, 2.0))
            gains.append(channel_gain)

            del values_a, values_b

        for channel in range(3):
            warped_b[:, :, channel] = cv2.convertScaleAbs(
                warped_b[:, :, channel],
                alpha=gains[channel],
                beta=0,
            )

        info["brightness_gain_bgr"] = gains
        del sample_mask, sample_a, sample_b
    else:
        info["brightness_gain_bgr"] = [1.0, 1.0, 1.0]
        info["alignment_warning"] = (
            "The warped images do not overlap. Check the image pair "
            "and estimated alignment."
        )

    del overlap
    gc.collect()

    # ------------------------------
    # 7. Feather blending in strips
    # ------------------------------
    _notify(progress_callback, "Blending the panorama...")

    distance_a = cv2.distanceTransform(mask_a, cv2.DIST_L2, 3)
    distance_b = cv2.distanceTransform(mask_b, cv2.DIST_L2, 3)

    panorama = np.zeros(
        (panorama_height, panorama_width, 3),
        dtype=np.uint8,
    )

    for y_start in range(0, panorama_height, strip_height):
        y_end = min(y_start + strip_height, panorama_height)

        a_strip = warped_a[y_start:y_end].astype(np.float32)
        b_strip = warped_b[y_start:y_end].astype(np.float32)

        da = distance_a[y_start:y_end]
        db = distance_b[y_start:y_end]
        ma = mask_a[y_start:y_end]
        mb = mask_b[y_start:y_end]

        denominator = da + db + 1e-6
        weight_a = da / denominator
        weight_b = db / denominator

        blended = (
            a_strip * weight_a[:, :, None]
            + b_strip * weight_b[:, :, None]
        )

        only_a = (ma == 1) & (mb == 0)
        only_b = (ma == 0) & (mb == 1)

        blended[only_a] = a_strip[only_a]
        blended[only_b] = b_strip[only_b]

        panorama[y_start:y_end] = np.clip(
            blended, 0, 255
        ).astype(np.uint8)

        del a_strip, b_strip, blended
        del denominator, weight_a, weight_b, only_a, only_b
        gc.collect()

    del distance_a, distance_b, warped_a, warped_b
    gc.collect()

    # ------------------------------
    # 8. Crop empty borders
    # ------------------------------
    _notify(progress_callback, "Cropping empty borders...")

    valid_mask = cv2.bitwise_or(mask_a, mask_b)
    coordinates = cv2.findNonZero(valid_mask)

    if coordinates is None:
        raise ValueError("No valid pixels were produced.")

    x, y, crop_width, crop_height = cv2.boundingRect(coordinates)
    final_panorama = panorama[
        y:y + crop_height,
        x:x + crop_width
    ].copy()

    info["output_size"] = (
        int(final_panorama.shape[1]),
        int(final_panorama.shape[0]),
    )

    del panorama, valid_mask, coordinates, mask_a, mask_b
    gc.collect()

    _notify(progress_callback, "Stitching completed.")

    return final_panorama, info
