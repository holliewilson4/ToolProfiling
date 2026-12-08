import base64
import hashlib
import io
import zipfile
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import streamlit as st
from PIL import Image



# Streamlit page and application settings

st.set_page_config(page_title="Tool Profiling", page_icon="🛠️", layout="wide")

st.title("🛠️ Tool Profiling")
st.caption(
    "Capture a shadowbox photograph directly in your browser, or upload an image, "
    "to generate individual tool DXFs."
)

MIN_CONTOUR_AREA = 2500
DISPLAY_MAX_WIDTH = 1000
DISPLAY_MAX_HEIGHT = 650
# Show much more of the original camera detail in the selected-image preview.
# This only changes the on-screen display size; the captured image itself is
# kept at its original resolution for processing.
UPLOAD_PREVIEW_WIDTH = 1000
UPLOAD_PREVIEW_HEIGHT = 750
LIGHTBED_PREVIEW_WIDTH = 760
LIGHTBED_PREVIEW_HEIGHT = 560


# CUSTOM BROWSER CAMERA SETTINGS
# Live positioning happens locally in the browser. A high-resolution still
# image is transferred to Python only after the user presses Capture.
CAMERA_PREVIEW_REQUEST_WIDTH = 1280
CAMERA_PREVIEW_REQUEST_HEIGHT = 960
CAMERA_PREVIEW_FPS = 15
CAMERA_PREVIEW_MAX_FPS = 20
CUSTOM_CAMERA_COMPONENT_KEY = "tool_profiling_custom_browser_camera"

# The corrected image is generated at this resolution.
# DXF dimensions are still exported in millimetres.
OUTPUT_PIXELS_PER_MM = 3.0


# Image loading and display

def correct_lens_distortion(image):
    """No pre-calibrated lens file is required; correction is estimated from the lightbed."""
    return image


def read_image(uploaded_file):
    data = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("The uploaded file could not be read as an image.")

    return image

def display_sized(image, max_width=DISPLAY_MAX_WIDTH, max_height=DISPLAY_MAX_HEIGHT):
    h, w = image.shape[:2]
    factor = min(max_width / w, max_height / h, 1.0)

    new_w = max(1, int(w * factor))
    new_h = max(1, int(h * factor))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)



# Custom browser camera component
# Camera preview and capture run in the user's browser using getUserMedia.
# Only a compressed still photograph is sent back to Python. This avoids
# continuous WebRTC video transport and does not require STUN/TURN services.

CUSTOM_CAMERA_HTML = """
<div class="tp-camera">
  <div class="tp-camera-controls">
    <label for="tp-camera-device">Camera</label>
    <button id="tp-camera-start" type="button">Start camera</button>
    <select id="tp-camera-device">
      <option value="">Default camera</option>
    </select>
    <button id="tp-camera-capture" type="button" disabled>Capture image</button>
    <button id="tp-camera-stop" type="button" disabled>Stop camera</button>
  </div>
  <div class="tp-camera-video-wrap">
    <video id="tp-camera-video" autoplay playsinline muted></video>
    <div id="tp-camera-placeholder">Waiting on Camera Connection...</div>
  </div>
  <div class="tp-camera-help">Position the lightbed using the live preview, then capture your photograph.</div>
</div>
"""

CUSTOM_CAMERA_CSS = """
.tp-camera { width: 100%; font-family: var(--st-font, sans-serif); color: var(--st-text-color); }
.tp-camera-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 12px; }
.tp-camera-controls label { font-size: 0.9rem; font-weight: 600; }
.tp-camera-controls select { min-width: 210px; max-width: 100%; padding: 8px; border: 1px solid var(--st-border-color, #999); border-radius: 6px; background: var(--st-secondary-background-color, #fff); color: var(--st-text-color); }
.tp-camera-controls button { padding: 8px 12px; border: 1px solid var(--st-border-color, #999); border-radius: 7px; background: var(--st-secondary-background-color, #f5f5f5); color: var(--st-text-color); cursor: pointer; }
.tp-camera-controls button:disabled { opacity: 0.45; cursor: not-allowed; }
.tp-camera-controls button#tp-camera-capture { background: var(--st-primary-color, #ff4b4b); border-color: var(--st-primary-color, #ff4b4b); color: white; font-weight: 600; }
.tp-camera-controls button#tp-camera-start { background: var(--st-primary-color, #ff4b4b); border-color: var(--st-primary-color, #ff4b4b); color: white; font-weight: 600; }
.tp-camera-video-wrap { position: relative; width: 100%; max-width: 760px; aspect-ratio: 4 / 3; background: #111; border-radius: 9px; overflow: hidden; display: flex; align-items: center; justify-content: center; }
#tp-camera-video { display: block; width: 100%; height: 100%; object-fit: contain; background: #111; }
#tp-camera-placeholder { position: absolute; color: #eee; padding: 20px; text-align: center; }
#tp-camera-status { margin-top: 9px; font-size: 0.9rem; font-weight: 600; }
.tp-camera-help { margin-top: 5px; font-size: 0.8rem; color: var(--st-text-color); opacity: 0.75; }
"""

CUSTOM_CAMERA_JS = r"""
export default function(component) {
  const { parentElement, setStateValue, data } = component;
  const video = parentElement.querySelector("#tp-camera-video");
  const deviceSelect = parentElement.querySelector("#tp-camera-device");
  const startButton = parentElement.querySelector("#tp-camera-start");
  const captureButton = parentElement.querySelector("#tp-camera-capture");
  const stopButton = parentElement.querySelector("#tp-camera-stop");
  const status = parentElement.querySelector(".tp-camera-help");
  const placeholder = parentElement.querySelector("#tp-camera-placeholder");

  if (data?.has_capture) {
    const controls = parentElement.querySelector(".tp-camera-controls");
    const videoWrap = parentElement.querySelector(".tp-camera-video-wrap");
    if (controls) controls.style.display = "none";
    if (videoWrap) videoWrap.style.display = "none";
    if (status) status.textContent = "Image captured. Use Retake image below if you want to take another photograph.";
    return () => {};
  }

  let stream = null;
  let busy = false;
  const PREVIEW_WIDTH = data?.preview_width || 1280;
  const PREVIEW_HEIGHT = data?.preview_height || 960;
  const PREVIEW_FPS = data?.preview_fps || 15;
  const PREVIEW_MAX_FPS = data?.preview_max_fps || 20;

  function setStatus(message, isError = false) {
    if (!status) return;
    status.textContent = message;
    status.style.color = isError ? "#d9534f" : "var(--st-text-color)";
  }

  function stopTracks() {
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      stream = null;
    }
    video.srcObject = null;
  }

  async function refreshDeviceList() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cameras = devices.filter(device => device.kind === "videoinput");
      const selected = stream?.getVideoTracks().length
        ? stream.getVideoTracks()[0].getSettings().deviceId
        : deviceSelect.value;
      deviceSelect.innerHTML = "";
      cameras.forEach((camera, index) => {
        const option = document.createElement("option");
        option.value = camera.deviceId;
        option.textContent = camera.label || `Camera ${index + 1}`;
        deviceSelect.appendChild(option);
      });
      if (selected && cameras.some(camera => camera.deviceId === selected)) {
        deviceSelect.value = selected;
      }
    } catch (error) {
      // Device enumeration is optional; the default camera can still work.
    }
  }

  async function startCamera(preferredDeviceId = "") {
    if (busy) return;
    busy = true;
    startButton.disabled = true;
    captureButton.disabled = true;
    setStatus("Requesting camera permission…");
    try {
      stopTracks();
      const videoConstraints = {
        width: { ideal: PREVIEW_WIDTH },
        height: { ideal: PREVIEW_HEIGHT },
        frameRate: { ideal: PREVIEW_FPS, max: PREVIEW_MAX_FPS }
      };
      if (preferredDeviceId) videoConstraints.deviceId = { exact: preferredDeviceId };

      stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false
      });
      video.srcObject = stream;
      await video.play();
      placeholder.style.display = "none";
      await refreshDeviceList();

      const settings = stream.getVideoTracks()[0].getSettings();
      const width = settings.width || video.videoWidth;
      const height = settings.height || video.videoHeight;
      setStatus(`Camera running — ${width} × ${height} pixels. Position the lightbed and capture when ready.`);
      captureButton.disabled = false;
      stopButton.disabled = false;
      startButton.textContent = "Restart camera";
    } catch (error) {
      stopTracks();
      placeholder.style.display = "block";
      let message = error?.message || String(error);
      if (error?.name === "NotAllowedError") {
        message = "Camera permission was denied. Allow camera access in your browser's site settings and try again.";
      } else if (error?.name === "NotFoundError") {
        message = "No camera was found. Check that the USB camera is connected.";
      } else if (error?.name === "NotReadableError") {
        message = "The camera may already be in use by another application. Close other camera apps and try again.";
      }
      setStatus(message, true);
      startButton.disabled = false;
      captureButton.disabled = true;
      stopButton.disabled = true;
    } finally {
      busy = false;
    }
  }

  async function capturePhotograph() {
    if (!stream || video.readyState < 2 || busy) return;
    busy = true;
    captureButton.disabled = true;
    setStatus("Switching camera to its highest available capture resolution…");

    let captureStream = null;
    let captureFailed = false;
    let captureErrorMessage = "";
    try {
      const previewTrack = stream.getVideoTracks()[0];
      const deviceId = previewTrack.getSettings().deviceId;
      let blob = null;
      let width = 0;
      let height = 0;

      // Keep the positioning preview at 1280 × 960, but open a separate,
      // temporary stream for the photograph at the camera's highest mode.
      // 8000 × 6000 is an ideal request, not a forced resolution: the browser
      // selects the highest mode the connected camera actually supports.
      stopTracks();
      const highResConstraints = {
        width: { ideal: 8000 },
        height: { ideal: 6000 },
        frameRate: { ideal: 5, max: 15 }
      };
      if (deviceId) highResConstraints.deviceId = { exact: deviceId };

      captureStream = await navigator.mediaDevices.getUserMedia({
        video: highResConstraints,
        audio: false
      });
      const captureTrack = captureStream.getVideoTracks()[0];

      // Prefer a native still photograph where the browser/camera supports it.
      if (typeof window.ImageCapture === "function") {
        try {
          const imageCapture = new ImageCapture(captureTrack);
          let photoSettings = {};
          try {
            const capabilities = await imageCapture.getPhotoCapabilities();
            if (capabilities.imageWidth?.max) photoSettings.imageWidth = capabilities.imageWidth.max;
            if (capabilities.imageHeight?.max) photoSettings.imageHeight = capabilities.imageHeight.max;
          } catch (capabilityError) {
            // Continue with the high-resolution video frame if unavailable.
          }
          blob = await imageCapture.takePhoto(photoSettings);
          const bitmap = await createImageBitmap(blob);
          width = bitmap.width;
          height = bitmap.height;
          bitmap.close();
        } catch (photoError) {
          blob = null;
        }
      }

      // Fallback is now a frame from the temporary high-resolution stream,
      // never the 1280 × 960 positioning preview.
      if (!blob) {
        const settings = captureTrack.getSettings();
        const captureVideo = document.createElement("video");
        captureVideo.autoplay = true;
        captureVideo.playsInline = true;
        captureVideo.muted = true;
        captureVideo.srcObject = captureStream;
        await captureVideo.play();
        await new Promise(resolve => {
          if (captureVideo.readyState >= 2) resolve();
          else captureVideo.onloadeddata = () => resolve();
        });
        width = captureVideo.videoWidth || settings.width || 0;
        height = captureVideo.videoHeight || settings.height || 0;
        if (!width || !height) throw new Error("The camera did not provide a usable high-resolution frame.");
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const context = canvas.getContext("2d", { alpha: false });
        context.drawImage(captureVideo, 0, 0, width, height);
        blob = await new Promise((resolve, reject) => {
          canvas.toBlob(
            result => result ? resolve(result) : reject(new Error("Could not encode the camera photograph.")),
            "image/jpeg",
            0.99
          );
        });
        captureVideo.srcObject = null;
      }

      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Could not read the captured photograph."));
        reader.readAsDataURL(blob);
      });
      setStateValue("capture", {
        data_url: dataUrl,
        width: width,
        height: height,
        file_size: blob.size,
        captured_at: new Date().toISOString()
      });
    } catch (error) {
      captureFailed = true;
      captureErrorMessage = error?.message || String(error);
      setStatus(`High-resolution capture failed: ${captureErrorMessage}. Restart the camera and try again.`, true);
    } finally {
      if (captureStream) captureStream.getTracks().forEach(track => track.stop());
      busy = false;
      if (captureFailed) {
        startButton.disabled = false;
        captureButton.disabled = true;
        stopButton.disabled = true;
      }
    }
  }

  function stopCamera() {
    stopTracks();
    placeholder.style.display = "block";
    setStatus("Camera stopped.");
    startButton.disabled = false;
    captureButton.disabled = true;
    stopButton.disabled = true;
  }

  const onStartClick = () => startCamera(deviceSelect.value);
  const onCaptureClick = () => capturePhotograph();
  const onStopClick = () => stopCamera();
  const onDeviceChange = () => {
    if (stream) startCamera(deviceSelect.value);
  };
  startButton.addEventListener("click", onStartClick);
  captureButton.addEventListener("click", onCaptureClick);
  stopButton.addEventListener("click", onStopClick);
  deviceSelect.addEventListener("change", onDeviceChange);

  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("This browser does not support camera access. Use a recent version of Chrome or Edge over HTTPS.", true);
    startButton.disabled = true;
  }

  return () => {
    stopTracks();
    startButton.removeEventListener("click", onStartClick);
    captureButton.removeEventListener("click", onCaptureClick);
    stopButton.removeEventListener("click", onStopClick);
    deviceSelect.removeEventListener("change", onDeviceChange);
  };
}
"""


browser_camera_component = st.components.v2.component(
    name="tool_profiling_browser_camera",
    html=CUSTOM_CAMERA_HTML,
    css=CUSTOM_CAMERA_CSS,
    js=CUSTOM_CAMERA_JS,
)




# Automatic lightbed detection


def order_corners(points):
    """
    Return four corners in this order:
    top-left, top-right, bottom-right, bottom-left.
    """
    points = np.asarray(points, dtype=np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(sums)]          # top-left
    ordered[2] = points[np.argmax(sums)]          # bottom-right
    ordered[1] = points[np.argmin(differences)]   # top-right
    ordered[3] = points[np.argmax(differences)]   # bottom-left

    return ordered


def quadrilateral_dimensions(corners):
    tl, tr, br, bl = corners

    top = np.linalg.norm(tr - tl)
    bottom = np.linalg.norm(br - bl)
    left = np.linalg.norm(bl - tl)
    right = np.linalg.norm(br - tr)

    average_width = (top + bottom) / 2
    average_height = (left + right) / 2

    return average_width, average_height


def find_bed_corners(image, bed_width_mm, bed_height_mm):
    """
    Try to locate the rectangular lightbed automatically.

    The detector searches image edges and several thresholded versions
    of the image for a large, convex four-corner contour. It ranks
    candidates using their area and approximate aspect ratio.

    This works best when the lightbed has a visible border that contrasts
    with the surrounding surface.
    """
    image_height, image_width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    target_ratio = bed_width_mm / bed_height_mm
    candidates = []

    # Several detection methods help with different lighting conditions.
    edge_versions = []

    edges = cv2.Canny(blurred, 40, 130)
    edge_versions.append(edges)

    for threshold_value in (70, 100, 130, 160, 190, 220):
        _, threshold = cv2.threshold(
            blurred,
            threshold_value,
            255,
            cv2.THRESH_BINARY
        )
        edge_versions.append(threshold)

        _, threshold_inverse = cv2.threshold(
            blurred,
            threshold_value,
            255,
            cv2.THRESH_BINARY_INV
        )
        edge_versions.append(threshold_inverse)

    kernel = np.ones((5, 5), np.uint8)

    for version in edge_versions:
        closed = cv2.morphologyEx(
            version,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=2
        )

        contours, _ = cv2.findContours(
            closed,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)
            image_area = image_width * image_height
            area_ratio = area / image_area

            # Ignore tiny objects and contours that are effectively
            # the entire photograph.
            if area_ratio < 0.12 or area_ratio > 0.97:
                continue

            perimeter = cv2.arcLength(contour, True)

            for epsilon_factor in (0.015, 0.02, 0.03, 0.04):
                approx = cv2.approxPolyDP(
                    contour,
                    epsilon_factor * perimeter,
                    True
                )

                if len(approx) != 4 or not cv2.isContourConvex(approx):
                    continue

                corners = order_corners(approx.reshape(4, 2))
                candidate_width, candidate_height = quadrilateral_dimensions(corners)

                if candidate_width <= 0 or candidate_height <= 0:
                    continue

                candidate_ratio = candidate_width / candidate_height

                # Compare the candidate's apparent ratio with the
                # dimensions entered by the user.
                ratio_error = abs(np.log(candidate_ratio / target_ratio))

                # Prefer large candidates with a plausible aspect ratio.
                score = area_ratio * np.exp(-2.0 * ratio_error)

                candidates.append((score, corners, contour))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_corners, best_contour = candidates[0]

    # A very poor match is more likely to be a false detection.
    if best_score < 0.08:
        return None

    return best_corners, best_contour


def _radially_correct_points(points, image_shape, k1, k2):
    """Map observed points to an undistorted image using a centred radial model."""
    height, width = image_shape[:2]
    cx, cy = width / 2.0, height / 2.0
    radius_scale = max(width, height) / 2.0
    delta = np.asarray(points, dtype=np.float64) - np.array([cx, cy])
    x = delta[:, 0] / radius_scale
    y = delta[:, 1] / radius_scale
    r2 = x * x + y * y
    factor = 1.0 + k1 * r2 + k2 * r2 * r2
    return np.column_stack((cx + delta[:, 0] * factor,
                            cy + delta[:, 1] * factor))


def _line_fit_error(points):
    if len(points) < 12:
        return 1e6
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    dx = pts[:, 0, 0] - x0
    dy = pts[:, 0, 1] - y0
    residual = np.abs(-vy * dx + vx * dy)
    # Trim a small number of outliers caused by glare and border markings.
    cutoff = np.percentile(residual, 85)
    kept = residual[residual <= cutoff]
    return float(np.mean(kept * kept)) if len(kept) else 1e6


def estimate_lightbed_radial_distortion(contour, corners, image_shape):
    """Estimate radial lens distortion from the four known-straight lightbed edges.

    This is a constrained plumb-line estimate, not a full intrinsic camera
    calibration. It uses the image centre as the distortion centre and only
    accepts a small correction when all four bed edges support it.
    """
    height, width = image_shape[:2]
    points = contour.reshape(-1, 2).astype(np.float64)
    if len(points) > 900:
        points = points[np.linspace(0, len(points) - 1, 900).astype(int)]

    # Assign each contour point to its nearest finite side of the detected bed.
    side_groups = [[] for _ in range(4)]
    for point in points:
        distances = []
        projections = []
        for i in range(4):
            a = corners[i].astype(np.float64)
            b = corners[(i + 1) % 4].astype(np.float64)
            vector = b - a
            length_sq = float(np.dot(vector, vector))
            if length_sq <= 1e-9:
                distances.append(float('inf'))
                projections.append(0.0)
                continue
            t = float(np.dot(point - a, vector) / length_sq)
            closest = a + np.clip(t, 0.0, 1.0) * vector
            distances.append(float(np.linalg.norm(point - closest)))
            projections.append(t)
        side = int(np.argmin(distances))
        if 0.04 < projections[side] < 0.96 and distances[side] < max(width, height) * 0.025:
            side_groups[side].append(point)

    side_groups = [np.asarray(group, dtype=np.float64) for group in side_groups]
    if sum(len(group) >= 20 for group in side_groups) < 4:
        return 0.0, 0.0

    radius_scale = max(width, height) / 2.0

    def objective(k1, k2):
        total = 0.0
        for group in side_groups:
            corrected = _radially_correct_points(group, image_shape, k1, k2)
            total += _line_fit_error(corrected) / (radius_scale * radius_scale)
        # Prefer the smallest correction when straightness is effectively equal.
        return total + 0.00002 * (k1 * k1 + k2 * k2)

    best = (objective(0.0, 0.0), 0.0, 0.0)
    # Coarse-to-fine search keeps this independent of SciPy and external files.
    for k1 in np.linspace(-0.35, 0.35, 29):
        for k2 in np.linspace(-0.20, 0.20, 17):
            score = objective(float(k1), float(k2))
            if score < best[0]:
                best = (score, float(k1), float(k2))

    _, best_k1, best_k2 = best
    for span1, span2, count in ((0.04, 0.025, 17), (0.01, 0.008, 13)):
        for k1 in np.linspace(best_k1 - span1, best_k1 + span1, count):
            for k2 in np.linspace(best_k2 - span2, best_k2 + span2, count):
                score = objective(float(k1), float(k2))
                if score < best[0]:
                    best = (score, float(k1), float(k2))
        _, best_k1, best_k2 = best

    # Reject implausibly large estimates; they usually indicate that the
    # selected contour was not the lightbed border.
    if abs(best_k1) > 0.25 or abs(best_k2) > 0.15:
        return 0.0, 0.0

    # Require a meaningful reduction in edge curvature before applying it.
    uncorrected = objective(0.0, 0.0)
    corrected = objective(best_k1, best_k2)
    if uncorrected <= 1e-10 or corrected > uncorrected * 0.92:
        return 0.0, 0.0
    return best_k1, best_k2


def undistort_from_lightbed(image, k1, k2):
    """Apply the inverse radial mapping estimated from the lightbed boundary."""
    if abs(k1) < 1e-7 and abs(k2) < 1e-7:
        return image
    height, width = image.shape[:2]
    cx, cy = width / 2.0, height / 2.0
    radius_scale = max(width, height) / 2.0
    yy, xx = np.indices((height, width), dtype=np.float32)
    xu = (xx - cx) / radius_scale
    yu = (yy - cy) / radius_scale
    ru = np.sqrt(xu * xu + yu * yu)

    # Solve ru = rd * (1 + k1*rd^2 + k2*rd^4) for each output pixel.
    rd = ru.copy()
    for _ in range(8):
        rd2 = rd * rd
        f = rd * (1.0 + k1 * rd2 + k2 * rd2 * rd2) - ru
        derivative = 1.0 + 3.0 * k1 * rd2 + 5.0 * k2 * rd2 * rd2
        rd -= f / np.maximum(derivative, 1e-6)
    ratio = np.ones_like(ru)
    nonzero = ru > 1e-8
    ratio[nonzero] = rd[nonzero] / ru[nonzero]
    map_x = (cx + (xx - cx) * ratio).astype(np.float32)
    map_y = (cy + (yy - cy) * ratio).astype(np.float32)
    return cv2.remap(image, map_x, map_y, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


def auto_correct_lightbed_distortion(image, bed_width_mm, bed_height_mm):
    """Estimate and correct lens curvature from the lightbed, then redetect it."""
    detected = find_bed_corners(image, bed_width_mm, bed_height_mm)
    if detected is None:
        return image, None, (0.0, 0.0)
    initial_corners, bed_contour = detected
    k1, k2 = estimate_lightbed_radial_distortion(
        bed_contour, initial_corners, image.shape
    )
    corrected_image = undistort_from_lightbed(image, k1, k2)
    corrected_detection = find_bed_corners(
        corrected_image, bed_width_mm, bed_height_mm
    )
    if corrected_detection is None:
        return image, initial_corners, (0.0, 0.0)
    corrected_corners, _ = corrected_detection
    return corrected_image, corrected_corners, (k1, k2)


def expand_bed_corners(corners, image_shape, margin_fraction=0.012):
    """Expand the detected quadrilateral slightly to retain its complete outer edge."""
    points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    centre = points.mean(axis=0)
    expanded = centre + (points - centre) * (1.0 + margin_fraction)

    # Keep source coordinates inside the photograph; warpPerspective will
    # otherwise fill areas outside the camera frame with black pixels.
    height, width = image_shape[:2]
    expanded[:, 0] = np.clip(expanded[:, 0], 0, width - 1)
    expanded[:, 1] = np.clip(expanded[:, 1], 0, height - 1)
    return expanded.astype(np.float32)


def crop_and_calibrate(image, corners, bed_width_mm, bed_height_mm):
    """
    Perspective-correct and crop the photograph to the detected bed.

    The output image is generated at a fixed pixels-per-mm resolution.
    This makes the pixel-to-mm conversion consistent in both directions.
    """
    output_width = max(1, int(round(bed_width_mm * OUTPUT_PIXELS_PER_MM)))
    output_height = max(1, int(round(bed_height_mm * OUTPUT_PIXELS_PER_MM)))

    source = expand_bed_corners(corners, image.shape)

    destination = np.float32([
        [0, 0],
        [output_width - 1, 0],
        [output_width - 1, output_height - 1],
        [0, output_height - 1]
    ])

    transform = cv2.getPerspectiveTransform(source, destination)

    corrected = cv2.warpPerspective(
        image,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC
    )

    # Since output pixels are generated at OUTPUT_PIXELS_PER_MM,
    # this is the exact scale used for DXF export.
    scale_mm_per_pixel = 1.0 / OUTPUT_PIXELS_PER_MM

    return corrected, scale_mm_per_pixel


def draw_bed_detection(image, corners, bed_width_mm, bed_height_mm):
    """
    Create a top-down, greyscale lightbed preview with 10 mm of surrounding
    photograph visible on every side. The green rectangle marks the detected
    bed boundary; the surrounding area lets the user check what was excluded.
    """
    margin_mm = 10.0
    preview_pixels_per_mm = 1.5

    margin_px = int(round(margin_mm * preview_pixels_per_mm))
    bed_width_px = max(1, int(round(bed_width_mm * preview_pixels_per_mm)))
    bed_height_px = max(1, int(round(bed_height_mm * preview_pixels_per_mm)))
    output_width = bed_width_px + 2 * margin_px
    output_height = bed_height_px + 2 * margin_px

    source = expand_bed_corners(corners, image.shape)
    destination = np.float32([
        [margin_px, margin_px],
        [margin_px + bed_width_px - 1, margin_px],
        [margin_px + bed_width_px - 1, margin_px + bed_height_px - 1],
        [margin_px, margin_px + bed_height_px - 1]
    ])

    transform = cv2.getPerspectiveTransform(source, destination)
    context = cv2.warpPerspective(
        image,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(35, 35, 35)
    )

    gray = cv2.cvtColor(context, cv2.COLOR_BGR2GRAY)
    preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Mark the actual detected lightbed edge, leaving the 10 mm context visible.
    cv2.rectangle(
        preview,
        (margin_px, margin_px),
        (margin_px + bed_width_px - 1, margin_px + bed_height_px - 1),
        (0, 200, 0),
        2
    )
    return preview


# Tool contour processing

def create_mask(image, threshold_value=140):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    _, threshold = cv2.threshold(
        blur,
        int(threshold_value),
        255,
        cv2.THRESH_BINARY_INV
    )

    kernel = np.ones((3, 3), np.uint8)
    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_CLOSE,
        kernel
    )
    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_OPEN,
        kernel
    )

    return threshold


def extract_tools(mask, min_area):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    valid = [
        contour for contour in contours
        if cv2.contourArea(contour) >= min_area
    ]

    return sorted(
        valid,
        key=lambda contour: cv2.boundingRect(contour)[0]
    )


def simplify_contour(contour, factor):
    epsilon = factor * cv2.arcLength(contour, True)
    return cv2.approxPolyDP(contour, epsilon, True)


def offset_contour(contour, offset_mm, scale_mm_per_pixel):
    """
    Expand or contract one tool contour by the requested distance in mm.
    Positive values expand outwards; negative values contract inwards.
    Supersampling gives the offset finer resolution than the working image.
    """
    if abs(offset_mm) < 1e-9:
        return contour.copy()

    supersample = 4
    radius_px = int(round(
        abs(float(offset_mm)) / scale_mm_per_pixel * supersample
    ))
    if radius_px == 0:
        return contour.copy()

    x, y, width, height = cv2.boundingRect(contour)
    padding = radius_px + 3 * supersample

    mask = np.zeros(
        (
            height * supersample + 2 * padding,
            width * supersample + 2 * padding
        ),
        dtype=np.uint8
    )

    shifted_contour = np.rint(
        (contour.astype(np.float32) - np.array([[[x, y]]], dtype=np.float32))
        * supersample
    ).astype(np.int32)
    shifted_contour[:, 0, 0] += padding
    shifted_contour[:, 0, 1] += padding
    cv2.drawContours(mask, [shifted_contour], -1, 255, thickness=cv2.FILLED)

    kernel_size = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    if offset_mm > 0:
        adjusted_mask = cv2.dilate(mask, kernel, iterations=1)
    else:
        adjusted_mask = cv2.erode(mask, kernel, iterations=1)

    adjusted_contours, _ = cv2.findContours(
        adjusted_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not adjusted_contours:
        return contour.copy()

    # Retain the largest resulting outline if a large inward offset
    # causes a narrow section of the shape to separate.
    adjusted = max(adjusted_contours, key=cv2.contourArea).astype(np.float32)
    adjusted[:, 0, 0] = adjusted[:, 0, 0] / supersample + x - padding / supersample
    adjusted[:, 0, 1] = adjusted[:, 0, 1] / supersample + y - padding / supersample

    return adjusted



# DXF and ZIP export

def contour_points(contour, scale):
    points = [
        (
            float(point[0][0] * scale),
            float(-point[0][1] * scale)
        )
        for point in contour
    ]

    if points:
        points.append(points[0])

    return points


def make_dxf(contours, names, scale):
    doc = ezdxf.new("R2010")
    modelspace = doc.modelspace()

    for contour in contours:
        points = contour_points(contour, scale)

        if len(points) >= 4:
            modelspace.add_lwpolyline(points, close=True)

    buffer = io.StringIO()
    doc.write(buffer)

    return buffer.getvalue().encode("utf-8")


def make_single_dxf(contour, scale):
    return make_dxf([contour], [""], scale)


def make_zip(contours, names, scale):
    memory = io.BytesIO()

    with zipfile.ZipFile(
        memory,
        "w",
        zipfile.ZIP_DEFLATED
    ) as zip_file:

        for contour, name in zip(contours, names):
            safe_name = "".join(
                character if character.isalnum() or character in "-_ "
                else "_"
                for character in name
            ).strip()

            safe_name = safe_name or "Tool"

            zip_file.writestr(
                f"{safe_name}_dxf.dxf",
                make_single_dxf(contour, scale)
            )

    memory.seek(0)
    return memory.getvalue()




def smooth_contour(contour, scale_mm_per_pixel, close_mm=2.0, sigma_mm=1.5):
    """
    Smooth an offset outline for CNC machining WITHOUT ever moving it inwards.

    The outline is filled as a supersampled mask, then:
      1. A morphological closing rounds concave corners. Closing can only
         add material, so the shape never shrinks.
      2. A Gaussian blur is thresholded to round the remaining small
         bumps and jagged points. The threshold is chosen low enough that
         the smoothed shape still contains the whole closed shape.
      3. The result is united with the closed shape, which guarantees that
         every point of the incoming outline lies inside the output.
    """
    supersample = 4
    pixels_per_mm = supersample / scale_mm_per_pixel
    close_radius = int(round(close_mm * pixels_per_mm))
    sigma = sigma_mm * pixels_per_mm

    points = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
    if len(points) < 3:
        return points.copy()

    bx, by, bw, bh = cv2.boundingRect(np.rint(points).astype(np.int32))
    padding = close_radius + int(np.ceil(4 * sigma)) + 4 * supersample

    mask = np.zeros(
        (bh * supersample + 2 * padding, bw * supersample + 2 * padding),
        dtype=np.uint8
    )
    shifted = np.rint(
        (points - np.array([[[bx, by]]], dtype=np.float32)) * supersample
    ).astype(np.int32)
    shifted[:, 0, 0] += padding
    shifted[:, 0, 1] += padding
    cv2.drawContours(mask, [shifted], -1, 255, thickness=cv2.FILLED)

    # 1. Outward-only rounding of concave corners.
    closed = mask
    if close_radius > 0:
        kernel_size = 2 * close_radius + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    inside = closed > 0

    # 2. Blur and threshold; the threshold never goes above 0.5 and is
    # lowered until every pixel of the closed shape is retained.
    blurred = cv2.GaussianBlur(
        inside.astype(np.float32), (0, 0), sigma
    )
    threshold = float(np.clip(blurred[inside].min(), 0.25, 0.5))
    smoothed = blurred >= threshold

    # 3. Containment guarantee, plus one supersampled pixel of margin so
    # the traced edge sits outside the filled region, not on it.
    result = (smoothed | inside).astype(np.uint8) * 255
    result = cv2.dilate(result, np.ones((3, 3), np.uint8))

    found, _ = cv2.findContours(
        result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not found:
        return points.copy()
    best = max(found, key=cv2.contourArea).astype(np.float32)
    best[:, 0, 0] = (best[:, 0, 0] - padding) / supersample + bx
    best[:, 0, 1] = (best[:, 0, 1] - padding) / supersample + by

    # Very fine simplification (0.1 px, about 0.03 mm) to keep DXFs light.
    return cv2.approxPolyDP(best, 0.1, True).astype(np.float32)


def build_outline(contour, offset_mm, scale_mm_per_pixel):
    """Offset a tool outline; smooth it only when an offset is applied."""
    adjusted = offset_contour(contour, offset_mm, scale_mm_per_pixel)
    if offset_mm <= 0:
        return adjusted
    return smooth_contour(adjusted, scale_mm_per_pixel)


def make_tool_preview(image, original_contour, offset_contour):
    """Return a zoomed crop showing the original tool and its offset outline."""
    original = np.asarray(original_contour, dtype=np.int32)
    offset = np.asarray(offset_contour, dtype=np.int32)

    all_points = np.vstack((original.reshape(-1, 2), offset.reshape(-1, 2)))
    x, y, width, height = cv2.boundingRect(all_points)
    pad = max(18, int(round(max(width, height) * 0.12)))

    image_h, image_w = image.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(image_w, x + width + pad), min(image_h, y + height + pad)

    crop = image[y0:y1, x0:x1].copy()
    # Original tool edge in green; offset machining boundary in red.
    cv2.drawContours(crop, [original - np.array([[[x0, y0]]])],
                     -1, (0, 190, 0), 2, cv2.LINE_AA)
    cv2.drawContours(crop, [offset - np.array([[[x0, y0]]])],
                     -1, (0, 0, 255), 2, cv2.LINE_AA)
    return crop


@st.dialog("Tool preview", width="large")
def show_tool_preview(title, image):
    # Fit the preview to the browser window so the pop-up never needs scrolling.
    st.markdown(
        """
        <style>
        div[role="dialog"] img {
            max-height: 62vh;
            width: auto !important;
            max-width: 100% !important;
            object-fit: contain;
            display: block;
            margin: 0 auto;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    st.markdown(f"**Preview — {title}**")
    st.caption("Green: detected tool boundary. Red: smoothed offset boundary.")
    st.image(display_sized(image, max_width=1600, max_height=1200))


def annotate_image(corrected, contours, names):
    # Keep the final preview monochrome so tool edges stand out clearly.
    gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
    output = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for contour, name in zip(contours, names):
        cv2.drawContours(
            output,
            [np.rint(contour).astype(np.int32)],
            -1,
            (0, 0, 255),
            3
        )

        x, y, width, height = cv2.boundingRect(contour)

        cv2.putText(
            output,
            name,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

    return output


def reject_detected_tool(index):
    rejected = set(st.session_state.get("rejected_tools", set()))
    rejected.add(index)
    st.session_state.rejected_tools = rejected


def restore_detected_tool(index):
    rejected = set(st.session_state.get("rejected_tools", set()))
    rejected.discard(index)
    st.session_state.rejected_tools = rejected


def clear_custom_camera_capture():
    """Clear the custom camera component's saved photograph before rerendering."""
    try:
        st.session_state[CUSTOM_CAMERA_COMPONENT_KEY]["capture"] = None
    except Exception:
        pass


# Session state

if "processed" not in st.session_state:
    st.session_state.processed = None

if "upload_id" not in st.session_state:
    st.session_state.upload_id = None









# User interface


st.subheader("1. Capture or upload your shadowbox image")

image_source = st.radio(
    "Choose how to capture the shadowbox image:",
    ["Integrated Camera", "Upload image"],
    horizontal=True,
    key="image_source_choice"
)

uploaded = None
original = None
current_id = None

if image_source == "Integrated Camera":
    st.caption(
        "Image Capture:"
    )

    existing_camera_state = st.session_state.get(CUSTOM_CAMERA_COMPONENT_KEY, {})
    has_camera_capture = bool(existing_camera_state.get("capture"))

    camera_result = browser_camera_component(
        key=CUSTOM_CAMERA_COMPONENT_KEY,
        data={
            "preview_width": CAMERA_PREVIEW_REQUEST_WIDTH,
            "preview_height": CAMERA_PREVIEW_REQUEST_HEIGHT,
            "preview_fps": CAMERA_PREVIEW_FPS,
            "preview_max_fps": CAMERA_PREVIEW_MAX_FPS,
            "has_capture": has_camera_capture,
        },
        default={"capture": None},
        on_capture_change=lambda: None,
    )

    camera_capture = getattr(camera_result, "capture", None)
    if camera_capture and camera_capture.get("data_url"):
        try:
            data_url = camera_capture["data_url"]
            encoded_image = data_url.split(",", 1)[1]
            image_bytes = base64.b64decode(encoded_image)
            image_array = np.frombuffer(image_bytes, dtype=np.uint8)
            original = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            if original is None:
                raise ValueError("The image could not be decoded.")
            # Lens distortion is estimated automatically from the lightbed during detection.

            photo_hash = hashlib.sha256(image_bytes).hexdigest()[:16]
            current_id = f"camera:{photo_hash}"
            captured_height, captured_width = original.shape[:2]
            st.success(
                f"Image captured "
                f"({captured_width} × {captured_height} pixels)."
            )

            st.button(
                "Retake image",
                key="retake_custom_camera_photo",
                on_click=clear_custom_camera_capture
            )

        except Exception as exc:
            st.error(f"Could not read the camera image: {exc}")
            st.stop()

else:
    uploaded = st.file_uploader(
        "Choose a shadowbox image",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded is not None:
        try:
            original = read_image(uploaded)
            current_id = f"upload:{uploaded.name}:{uploaded.size}"
        except Exception as exc:
            st.error(str(exc))
            st.stop()

if original is not None:
    if st.session_state.upload_id != current_id:
        st.session_state.upload_id = current_id
        st.session_state.processed = None
        st.session_state.pop("tool_names", None)
        st.session_state.pop("names_for", None)
        st.session_state.pop("rejected_tools", None)
        st.session_state.pop("preview_tool_index", None)
        st.session_state.pop("open_preview_index", None)


    st.write("Selected Image:")
    # Always show the untouched uploaded/captured photograph here.
    # Calibration results must never replace or modify the source preview.
    st.image(
        display_sized(original, max_width=1600, max_height=1200),
        use_container_width=True
    )

    st.subheader("2. Lightbed Dimensions")
    dimension_col1, dimension_col2 = st.columns(2)

    with dimension_col1:
        bed_width_mm = st.number_input(
            "Width (mm)",
            min_value=50.0,
            max_value=3000.0,
            value=440.0,
            step=10.0
        )

    with dimension_col2:
        bed_height_mm = st.number_input(
            "Height (mm)",
            min_value=50.0,
            max_value=3000.0,
            value=320.0,
            step=10.0
        )

    st.caption(
        "Enter the width and height of the lightbed. "
    )
    st.subheader("3. Detect, Crop and Calibrate the lightbed")

    st.write(
        "The application will search for the rectangular lightbed border, "
        "correct the photograph's perspective and crop everything outside the bed."
    )

    if st.button("Detect lightbed and calibrate", type="primary"):
        with st.spinner("Locating the lightbed and correcting the photograph..."):
            try:
                # Detect the lightbed directly in the original photograph.
                # The automatic radial correction was remapping the image before
                # calibration and could pull the outer lightbed edges inwards.
                # Keep the source pixels unchanged so the full bed remains available.
                detection = find_bed_corners(
                    original,
                    bed_width_mm,
                    bed_height_mm
                )
                if detection is None:
                    corners = None
                else:
                    corners, _ = detection

                lens_corrected_image = original
                distortion = (0.0, 0.0)

                if corners is None:
                    st.session_state.processed = None
                    st.error(
                        "The lightbed could not be identified confidently. "
                        "Try readjusting the camera and retaking the image. "
                    )
                else:
                    corrected, scale = crop_and_calibrate(
                        lens_corrected_image,
                        corners,
                        bed_width_mm,
                        bed_height_mm
                    )

                    st.session_state.processed = {
                        "corrected": corrected,
                        "corners": corners,
                        "lens_corrected_image": lens_corrected_image,
                        "distortion": distortion,
                        "scale": scale,
                        "bed_width_mm": bed_width_mm,
                        "bed_height_mm": bed_height_mm,
                        "image_name": Path(uploaded.name).stem if uploaded is not None else "Camera_Capture",
                        "upload_id": current_id
                    }

                    st.rerun()

            except Exception as exc:
                st.session_state.processed = None
                st.error(f"Automatic calibration failed: {exc}")

    result = st.session_state.processed

    if result and result.get("upload_id") == current_id:
        corrected = result["corrected"]
        scale = result["scale"]
        image_name = result["image_name"]

        st.success("Lightbed detected and image automatically calibrated.")

        st.write("Lightbed detection (greyscale, with approximately 10 mm of background around the bed)")
        detection_preview = draw_bed_detection(
            result.get("lens_corrected_image", original),
            result["corners"],
            result["bed_width_mm"],
            result["bed_height_mm"]
        )
        st.image(
            display_sized(
                detection_preview,
                max_width=1600,
                max_height=1200
            ),
            use_container_width=True
        )

        st.info(
            f"Calibrated dimensions: {result['bed_width_mm']:.1f} mm × "
            f"{result['bed_height_mm']:.1f} mm. "
            f"Scale: {scale:.4f} mm/pixel."
        )

        st.subheader("4. Detect tools")

        with st.expander("Adjust processing settings"):
            min_area = st.slider(
                "**Minimum contour area (pixels²)**",
                min_value=100,
                max_value=50000,
                value=MIN_CONTOUR_AREA,
                step=500
            )
            st.caption(
                "Sets the minimum size an object must be to be recognised as a tool.  \n"
            )

            simplify_factor = st.slider(
                "**Outline simplification (higher = fewer points)**",
                min_value=0.000,
                max_value=0.005,
                value=0.0004,
                step=0.0001,
                format="%.4f"

            )

            st.caption(
                "Controls how much detail is removed from the detected outline to create a simpler shape.  \n"
            )

            threshold_value = st.slider(
                "**Image threshold**",
                min_value=0,
                max_value=255,
                value=120
            )
            st.caption(
                "Controls how the image is separated into the tool and background, affecting how accurately the tool's edges are detected.  \n"
            )

        if st.button("Detect tools", type="primary"):
            try:
                mask = create_mask(
                    corrected,
                    threshold_value
                )

                raw_contours = extract_tools(
                    mask,
                    int(min_area)
                )

                contours = [
                    simplify_contour(contour, float(simplify_factor))
                    for contour in raw_contours
                ]

                st.session_state.pop("rejected_tools", None)
                st.session_state.pop("tool_names", None)
                st.session_state.pop("names_for", None)

                st.session_state.processed.update({
                    "contours": contours,
                    "min_area": int(min_area),
                    "simplify_factor": float(simplify_factor),
                    "threshold_value": int(threshold_value),
                    "tools_detected": True
                })

                st.rerun()

            except Exception as exc:
                st.error(f"Could not detect tools: {exc}")

        result = st.session_state.processed

        if result.get("tools_detected"):
            contours = result["contours"]

            st.subheader("5. Review and Name the Detected Tools")

            if not contours:
                st.warning(
                    "No tools were detected. Try lowering the minimum contour "
                    "area or adjusting the image threshold."
                )
            else:
                st.success(
                    f"Detected {len(contours)} candidate tool(s). "
                    "Check that each red outline follows a tool. You can reject "
                    "unwanted outlines below."
                )

                if (
                    "tool_names" not in st.session_state
                    or st.session_state.get("names_for") != current_id
                    or len(st.session_state.tool_names) != len(contours)
                ):
                    st.session_state.tool_names = [None] * len(contours)
                    st.session_state.names_for = current_id

                rejected = set(st.session_state.get("rejected_tools", set()))
                kept_indices = [i for i in range(len(contours)) if i not in rejected]

                # First show a numbered image of the outlines still being kept.
                preview = annotate_image(
                    corrected,
                    [contours[i] for i in kept_indices],
                    [f"Tool_{position + 1}" for position in range(len(kept_indices))]
                )

                st.subheader("Labelled image")
                st.image(
                    display_sized(
                        preview,
                        max_width=1600,
                        max_height=1200
                    ),
                    use_container_width=True
                )

                st.subheader("Keep, reject or restore outlines")
                if not kept_indices:
                    st.warning("All detected outlines have been rejected. Restore at least one tool to export DXF files.")

                for position, index in enumerate(kept_indices):
                    default_name = f"Tool_{position + 1}"
                    name_col, offset_col, preview_col, reject_col = st.columns(
                        [4, 2, 1, 1],
                        vertical_alignment="bottom"
                    )
                    with name_col:
                        entered_name = st.text_input(
                            f"Name for Tool {position + 1}",
                            value=st.session_state.tool_names[index] or default_name,
                            key=f"tool_name_{current_id}_{index}_{position}"
                        )
                        st.session_state.tool_names[index] = (
                            None if entered_name == default_name else entered_name
                        )
                    with offset_col:
                        st.number_input(
                            "Outline offset (mm)",
                            min_value=0.0,
                            max_value=20.0,
                            value=3.0,
                            step=0.1,
                            format="%.1f",
                            key=f"tool_offset_{current_id}_{index}"
                        )
                    with preview_col:
                        if st.button(
                            "Preview",
                            key=f"tool_preview_{current_id}_{index}"
                        ):
                            st.session_state.open_preview_index = index
                    with reject_col:
                        st.button(
                            "Reject",
                            key=f"reject_tool_{current_id}_{index}",
                            help="Exclude this outline from the preview and all DXF exports",
                            on_click=reject_detected_tool,
                            args=(index,)
                        )

                rejected = set(st.session_state.get("rejected_tools", set()))
                if rejected:
                    with st.expander(f"Rejected outlines ({len(rejected)}) — restore if needed"):
                        for index in sorted(rejected):
                            restore_col, action_col = st.columns([5, 1])
                            with restore_col:
                                st.write(f"Detected outline {index + 1}")
                            with action_col:
                                st.button(
                                    "Restore",
                                    key=f"restore_tool_{current_id}_{index}",
                                    on_click=restore_detected_tool,
                                    args=(index,)
                                )

                # Re-read the rejected list after the controls have been rendered.
                rejected = set(st.session_state.get("rejected_tools", set()))
                kept_indices = [i for i in range(len(contours)) if i not in rejected]
                kept_contours = [contours[i] for i in kept_indices]
                names = [
                    (st.session_state.tool_names[i] or f"Tool_{position + 1}").strip()
                    or f"Tool_{position + 1}"
                    for position, i in enumerate(kept_indices)
                ]

                offsets_mm = [
                    float(st.session_state.get(f"tool_offset_{current_id}_{i}", 0.0))
                    for i in kept_indices
                ]
                adjusted_contours = [
                    build_outline(contour, offset_mm, scale)
                    for contour, offset_mm in zip(kept_contours, offsets_mm)
                ]

                # Open the selected tool's preview in a pop-up. The flag is
                # consumed so the dialog does not reopen on later reruns.
                preview_index = st.session_state.pop("open_preview_index", None)
                if preview_index in kept_indices:
                    preview_position = kept_indices.index(preview_index)
                    tool_preview = make_tool_preview(
                        corrected,
                        kept_contours[preview_position],
                        adjusted_contours[preview_position]
                    )
                    show_tool_preview(names[preview_position], tool_preview)

                # This is the final named preview and is also the image downloaded.
                preview = annotate_image(corrected, adjusted_contours, names)

                st.subheader("6. Export files")

                if not kept_contours:
                    st.info("Restore or keep at least one outline before exporting.")
                else:
                    with st.expander(
                        "Choose which tools to include in the individual DXF downloads",
                        expanded=True
                    ):
                        selected_positions = []
                        for position, index in enumerate(kept_indices):
                            if st.checkbox(
                                names[position],
                                value=True,
                                key=f"tool_select_{current_id}_{index}"
                            ):
                                selected_positions.append(position)

                    selected_contours = [adjusted_contours[p] for p in selected_positions]
                    selected_names = [names[p] for p in selected_positions]

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.download_button(
                            "Download combined DXF",
                            data=make_dxf(adjusted_contours, names, scale),
                            file_name=f"{image_name}_entire_bed.dxf",
                            mime="application/dxf",
                            use_container_width=True
                        )

                    with col2:
                        st.download_button(
                            "Download individual DXFs (ZIP)",
                            data=make_zip(selected_contours, selected_names, scale),
                            file_name=f"{image_name}_individual_tools.zip",
                            mime="application/zip",
                            use_container_width=True,
                            disabled=not selected_positions
                        )

                    with col3:
                        success, encoded = cv2.imencode(".jpg", preview)

                        if success:
                            st.download_button(
                                "Download contoured image",
                                data=encoded.tobytes(),
                                file_name=f"{image_name}_Contoured.jpg",
                                mime="image/jpeg",
                                use_container_width=True
                            )

                st.caption(
                    "Locate your downloads within the browser. "
                )


st.divider()
st.caption(
    "Always inspect the detected boundary and DXF outlines before using "
    "the exported files for machining."
)


