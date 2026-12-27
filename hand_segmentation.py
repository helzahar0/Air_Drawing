"""Hand segmentation.

Public API
----------
get_hand_mask(frame) -> mask
    frame: BGR uint8 image, shape (H, W, 3)
    mask : uint8 array, shape (H, W), values 0 (background) or 255 (hand)

set_background(frame)
    Store a reference image of the scene WITHOUT the hand in it. When a background is
    set, only pixels that are both skin-coloured AND different from the background are
    kept, which removes skin-coloured walls, curtains and furniture. Call it again if the
    camera moves. set_background(None) removes the background (colour-only mode).

Notes
-----
* The module keeps state (the background), so get_hand_mask is not a pure function.
  It is not thread-safe: call both functions from the same thread.
* The camera must stay still after set_background() is called.
"""

import os
import time
import warnings

import cv2
import numpy as np

# ----------------------------- tunable parameters -----------------------------
YCRCB_LOWER = (0, 133, 77)       # (Y, Cr, Cb)
YCRCB_UPPER = (255, 173, 135)
# Hue is circular: skin can appear at both ends of the scale (0-20 and 160-180)
HSV_SKIN_RANGES = (
    ((0, 25, 50), (20, 150, 255)),
    ((160, 25, 50), (180, 150, 255)),
)
BACKGROUND_DIFF_THRESHOLD = 25   # minimum gray-level change to count as "not background"
BACKGROUND_UPDATE_RATE = 0.05    # how fast the background follows slow lighting changes
HAND_SAFE_MARGIN = 31            # pixels around the hand are never learned as background
GAIN_LIMITS = (0.7, 1.4)         # allowed global exposure compensation
MAX_PROCESSING_WIDTH = 640       # wider frames are processed at this width (speed)

# ----------------------------- module state -----------------------------------
_background = None               # float32 image at processing size
_background_input_shape = None   # shape of the frame given to set_background
_warned_shape_mismatch = False
_current_input_shape = None      # shape of the frame being processed


def _validate(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3):
        raise ValueError("frame must be a BGR uint8 image with shape (H, W, 3)")


def _prepare(frame):
    """Downscale wide frames, then blur to reduce noise."""
    height, width = frame.shape[:2]
    if width > MAX_PROCESSING_WIDTH:
        new_size = (MAX_PROCESSING_WIDTH, max(1, round(height * MAX_PROCESSING_WIDTH / width)))
        frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(frame, (5, 5), 0)


def set_background(frame):
    """Store the background image (scene without the hand), or clear it with None."""
    global _background, _background_input_shape, _warned_shape_mismatch
    _warned_shape_mismatch = False
    if frame is None:
        _background, _background_input_shape = None, None
        return
    _validate(frame)
    _background = _prepare(frame).astype(np.float32)
    _background_input_shape = frame.shape


def _skin_color_mask(blurred_frame):
    """Pixels whose colour is skin-like in BOTH YCrCb and HSV."""
    ycrcb_frame = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2YCrCb)
    hsv_frame = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2HSV)
    ycrcb_mask = cv2.inRange(ycrcb_frame, YCRCB_LOWER, YCRCB_UPPER)
    hsv_mask = np.zeros_like(ycrcb_mask)
    for lower, upper in HSV_SKIN_RANGES:
        hsv_mask = cv2.bitwise_or(hsv_mask, cv2.inRange(hsv_frame, lower, upper))
    return cv2.bitwise_and(ycrcb_mask, hsv_mask)


def _background_difference(blurred_frame):
    """Gray-level difference to the background after compensating global exposure changes.

    Webcams change exposure automatically when a hand enters the picture. The whole image
    gets brighter or darker, so the frame is first scaled to match the background's median
    brightness. Returns None when no usable background is set.
    """
    global _warned_shape_mismatch
    if _background is None:
        return None
    if _background_input_shape != _current_input_shape:
        if not _warned_shape_mismatch:
            warnings.warn("frame size differs from the background size; "
                          "ignoring the background. Call set_background() again.")
            _warned_shape_mismatch = True
        return None
    background_gray = cv2.cvtColor(_background.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    frame_gray = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2GRAY)
    gain = (float(np.median(background_gray[::4, ::4])) + 1.0) / (float(np.median(frame_gray[::4, ::4])) + 1.0)
    gain = float(np.clip(gain, *GAIN_LIMITS))
    compensated = np.clip(blurred_frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    difference = cv2.absdiff(compensated, _background.astype(np.uint8))
    return cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)


def get_hand_mask(frame):
    """Return a uint8 mask (0 or 255) with the same height and width as `frame`."""
    global _current_input_shape
    _validate(frame)
    _current_input_shape = frame.shape
    blurred_frame = _prepare(frame)

    # 1) Colour thresholding (YCrCb AND HSV)
    skin_mask = _skin_color_mask(blurred_frame)

    # 2) Background subtraction: keep only pixels that changed compared to the background
    difference_gray = _background_difference(blurred_frame)
    if difference_gray is not None:
        changed_mask = cv2.inRange(difference_gray, BACKGROUND_DIFF_THRESHOLD, 255)
        skin_mask = cv2.bitwise_and(skin_mask, changed_mask)

    # 3) Morphology: opening removes small noise, closing fills small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    closed_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, kernel)

    # 4) Connected components: keep only the largest one (the hand)
    component_count, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(
        closed_mask, connectivity=8)
    if component_count <= 1:
        hand_mask = np.zeros_like(closed_mask)
    else:
        largest_label = 1 + np.argmax(component_stats[1:, cv2.CC_STAT_AREA])
        hand_mask = np.where(component_labels == largest_label, 255, 0).astype(np.uint8)
        # 5) Hole filling (also fills fully enclosed background, e.g. inside an "OK" sign)
        outline, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(hand_mask, outline, -1, 255, cv2.FILLED)

    # 6) Let the background follow slow lighting changes. Only pixels that barely differ
    #    from the background and are away from the hand are learned, so a hand that was
    #    missed for a while is never absorbed into the background.
    if difference_gray is not None:
        margin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HAND_SAFE_MARGIN, HAND_SAFE_MARGIN))
        near_hand = cv2.dilate(hand_mask, margin_kernel) > 0
        learn_area = (difference_gray < BACKGROUND_DIFF_THRESHOLD) & ~near_hand
        _background[learn_area] += BACKGROUND_UPDATE_RATE * (
            blurred_frame[learn_area].astype(np.float32) - _background[learn_area])

    # Return the mask at the original frame size
    if hand_mask.shape != frame.shape[:2]:
        hand_mask = cv2.resize(hand_mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    return hand_mask


if __name__ == "__main__":
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera. Try cv2.VideoCapture(1).")

    print("Keys: B = save background (hand out of view), C = clear background, "
          "S = save image, Q = quit")
    while True:
        is_read, frame = camera.read()
        if not is_read:
            break
        frame = cv2.flip(frame, 1)  # mirror view

        hand_mask = get_hand_mask(frame)
        mask_bgr = cv2.cvtColor(hand_mask, cv2.COLOR_GRAY2BGR)
        shown = np.hstack([frame, mask_bgr])
        cv2.imshow("Frame | Mask  (B = background, C = clear, S = save, Q = quit)", shown)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("b"):
            set_background(frame)
            print("Background saved")
        elif key == ord("c"):
            set_background(None)
            print("Background cleared")
        elif key == ord("s"):
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     f"sample_{int(time.time())}.png")
            cv2.imwrite(save_path, shown)
            print("Saved to:", save_path)
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()