# Image Stitching Studio

A Streamlit web application that stitches two overlapping photographs into a panorama using:

- SIFT feature detection and descriptors
- Brute-force feature matching with Lowe's ratio test
- Homography estimation using RANSAC
- Projective image warping
- Sampled brightness compensation
- Memory-conscious feather blending
- Cropping and JPEG download

## Run locally

Use Python 3.10–3.12 if possible.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the app:

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Input tips

- Use two photographs of the same scene.
- Ensure they share a substantial overlapping region.
- Avoid moving objects and large changes in camera position.
- Images with clear texture and detail generally produce better matches.

## Memory limit

The stitching function defaults to a 12-million-pixel panorama canvas limit to reduce memory-related crashes. This is a safety limit, not a target output size.
