"""
Robust square/vinyl stand perspective detector with color-aware edges,
convex-hull quadrilateral fitting, and geometry + edge-support scoring.
"""

from typing import List, Optional, Tuple
import cv2
import numpy as np
from loguru import logger


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]       # Top-Left
    rect[2] = pts[np.argmax(s)]       # Bottom-Right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]    # Top-Right
    rect[3] = pts[np.argmax(diff)]    # Bottom-Left

    return rect


class PerspectiveDetector:
    """Isolates the foreground vinyl album quadrilateral while rejecting background furniture."""

    def __init__(self, min_area_ratio: float = 0.08, max_area_ratio: float = 0.78):
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio

    def detect_corners(self, frame: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        total_area = float(w * h)
        frame_center = np.array([w / 2.0, h / 2.0])

        # 1. Light peripheral mask (3%) to suppress frame-edge artifacts without clipping close sleeves
        margin_x = max(2, int(w * 0.03))
        margin_y = max(2, int(h * 0.03))
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[margin_y:h - margin_y, margin_x:w - margin_x] = 255

        # 2. Color-aware pre-processing in CIE Lab space (luminance + chromatic edges)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)
        l_ch, a_ch, b_ch = cv2.split(lab)

        l_smooth = cv2.bilateralFilter(l_ch, d=9, sigmaColor=75, sigmaSpace=75)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_smooth)

        a_smooth = cv2.GaussianBlur(a_ch, (5, 5), 0)
        b_smooth = cv2.GaussianBlur(b_ch, (5, 5), 0)

        candidates: List[Tuple[float, np.ndarray]] = []
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        support_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # 3. Multi-threshold Canny across luminance and color channels
        canny_configs = [(40, 120), (25, 80), (60, 160)]
        for low_th, high_th in canny_configs:
            edges_l = cv2.Canny(l_enhanced, low_th, high_th)
            c_low = max(20, low_th // 2)
            c_high = max(60, high_th // 2)
            edges_a = cv2.Canny(a_smooth, c_low, c_high)
            edges_b = cv2.Canny(b_smooth, c_low, c_high)

            edges = cv2.bitwise_or(edges_l, cv2.bitwise_or(edges_a, edges_b))
            edges = cv2.bitwise_and(edges, edges, mask=mask)

            # Single-iteration 5x5 closing seals small edge gaps without merging nearby furniture
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=1)
            dilated_edges = cv2.dilate(edges, support_kernel, iterations=1)

            # RETR_LIST preserves inner sleeves even when enclosed by a larger wall/shelf contour
            contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            for cnt in contours:
                cnt_area = cv2.contourArea(cnt)
                area_ratio = cnt_area / total_area

                if area_ratio < self.min_area_ratio or area_ratio > self.max_area_ratio:
                    continue

                peri = cv2.arcLength(cnt, True)
                if peri <= 0:
                    continue

                # Priority 1: Direct polygonal approximation (preserves exact perspective trapezoid)
                found_quad = False
                for eps in (0.02, 0.03, 0.04):
                    approx = cv2.approxPolyDP(cnt, eps * peri, True)
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        pts = approx.reshape(4, 2).astype(np.float32)
                        score = self._evaluate_geometry(
                            pts, cnt_area, dilated_edges, frame_center, total_area, w, h
                        )
                        if score > 0:
                            candidates.append((score, pts))
                            found_quad = True
                        break

                # Priority 2: Convex hull approximation (resists broken/dented edges while keeping perspective)
                if not found_quad:
                    hull = cv2.convexHull(cnt)
                    hull_peri = cv2.arcLength(hull, True)
                    if hull_peri > 0:
                        for eps in (0.02, 0.03, 0.04, 0.05):
                            approx = cv2.approxPolyDP(hull, eps * hull_peri, True)
                            if len(approx) == 4 and cv2.isContourConvex(approx):
                                pts = approx.reshape(4, 2).astype(np.float32)
                                score = self._evaluate_geometry(
                                    pts, cnt_area, dilated_edges, frame_center, total_area, w, h
                                ) * 0.95
                                if score > 0:
                                    candidates.append((score, pts))
                                    found_quad = True
                                break

                # Priority 3: Oriented minimum-area rectangle fallback (lowest weight, loses trapezoid tilt)
                if not found_quad:
                    rect = cv2.minAreaRect(cnt)
                    rw, rh = rect[1]
                    if rw > 0 and rh > 0 and (min(rw, rh) / max(rw, rh)) >= 0.55:
                        box = cv2.boxPoints(rect).astype(np.float32)
                        score = self._evaluate_geometry(
                            box, cnt_area, dilated_edges, frame_center, total_area, w, h
                        ) * 0.80
                        if score > 0:
                            candidates.append((score, box))

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            best_pts = candidates[0][1]
            ordered = order_points(best_pts)
            return [(int(np.clip(pt[0], 0, w - 1)), int(np.clip(pt[1], 0, h - 1))) for pt in ordered]

        logger.warning("[PerspectiveDetector] No vinyl-like quadrilateral isolated.")
        return None

    @staticmethod
    def _interior_angles_valid(ordered: np.ndarray, min_deg: float = 45.0, max_deg: float = 135.0) -> bool:
        """Verify that all 4 interior angles lie within realistic perspective bounds."""
        for i in range(4):
            p_prev = ordered[(i - 1) % 4]
            p_curr = ordered[i]
            p_next = ordered[(i + 1) % 4]

            v1 = p_prev - p_curr
            v2 = p_next - p_curr
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 < 1e-3 or n2 < 1e-3:
                return False

            cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            angle = float(np.degrees(np.arccos(cos_a)))
            if angle < min_deg or angle > max_deg:
                return False
        return True

    @staticmethod
    def _edge_support(ordered: np.ndarray, dilated_edges: np.ndarray, samples_per_side: int = 24) -> float:
        """Compute fraction of candidate perimeter pixels backed by actual image edges."""
        h, w = dilated_edges.shape[:2]
        hits = 0
        total = 4 * samples_per_side
        ts = np.linspace(0.05, 0.95, samples_per_side)

        for i in range(4):
            p1 = ordered[i]
            p2 = ordered[(i + 1) % 4]
            xs = np.clip((p1[0] + ts * (p2[0] - p1[0])).astype(np.int32), 0, w - 1)
            ys = np.clip((p1[1] + ts * (p2[1] - p1[1])).astype(np.int32), 0, h - 1)
            hits += int(np.count_nonzero(dilated_edges[ys, xs]))

        return hits / float(total)

    def _evaluate_geometry(
        self,
        pts: np.ndarray,
        cnt_area: float,
        dilated_edges: np.ndarray,
        frame_center: np.ndarray,
        total_area: float,
        w: int,
        h: int,
    ) -> float:
        ordered = order_points(pts)

        # 1. Side aspect ratio (allows foreshortened perspective down to 0.55)
        top = float(np.linalg.norm(ordered[1] - ordered[0]))
        right = float(np.linalg.norm(ordered[2] - ordered[1]))
        bottom = float(np.linalg.norm(ordered[3] - ordered[2]))
        left = float(np.linalg.norm(ordered[0] - ordered[3]))

        avg_w = (top + bottom) / 2.0
        avg_h = (right + left) / 2.0
        if avg_w < 10.0 or avg_h < 10.0:
            return 0.0

        aspect_ratio = min(avg_w, avg_h) / max(avg_w, avg_h)
        if aspect_ratio < 0.55:
            return 0.0

        # 2. Perspective angle sanity check
        if not self._interior_angles_valid(ordered):
            return 0.0

        # 3. Quad area & contour-to-quad solidity (rejects irregular blobs)
        quad_area = float(cv2.contourArea(ordered.astype(np.int32)))
        area_ratio = quad_area / total_area
        if area_ratio < self.min_area_ratio or area_ratio > self.max_area_ratio or quad_area <= 0:
            return 0.0

        solidity = min(1.0, cnt_area / quad_area)
        if solidity < 0.65:
            return 0.0

        # 4. Edge support along the 4 sides
        edge_score = self._edge_support(ordered, dilated_edges)
        if edge_score < 0.35:
            return 0.0

        # 5. Centrality & soft border penalty
        poly_center = ordered.mean(axis=0)
        dist_from_center = float(np.linalg.norm(poly_center - frame_center))
        max_possible_dist = float(np.linalg.norm(frame_center))
        centrality = max(0.0, 1.0 - (dist_from_center / (max_possible_dist * 0.80)))

        min_y, max_y = float(np.min(ordered[:, 1])), float(np.max(ordered[:, 1]))
        border_factor = 0.85 if (min_y < h * 0.03 or max_y > h * 0.97) else 1.0

        # 6. Preferred area score
        area_score = 1.0 if (0.12 <= area_ratio <= 0.68) else 0.5

        final_score = (
            (aspect_ratio * 0.30)
            + (edge_score * 0.25)
            + (solidity * 0.15)
            + (centrality * 0.20)
            + (area_score * 0.10)
        ) * border_factor
        return float(final_score)
