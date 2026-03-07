import io
import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter

from app.config import settings

logger = logging.getLogger(__name__)


class OCREngine:
    """Production-grade OCR with intelligent preprocessing."""

    def __init__(self):
        if settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

        self.supported_languages = self._get_supported_languages()

    def _get_supported_languages(self) -> List[str]:
        """Query Tesseract for installed languages."""
        try:
            langs = pytesseract.get_languages()
            return [lang for lang in settings.ocr_languages if lang in langs]
        except Exception as e:
            logger.warning(f"Could not query Tesseract languages: {e}")
            return ["eng"]

    def preprocess_image(
        self, image: Image.Image, preprocessing_config: Optional[Dict] = None
    ) -> np.ndarray:
        """
        Intelligent preprocessing pipeline:
        1. Grayscale conversion
        2. Noise reduction
        3. Deskewing
        4. Contrast enhancement
        5. Binarization (adaptive threshold)
        """
        config = preprocessing_config or {}

        # Convert to numpy array
        img_array = np.array(image)

        # Grayscale
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array

        # Noise reduction
        if config.get("denoise", True):
            gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)

        # Deskew
        if config.get("deskew", True):
            gray = self._deskew(gray)

        # Contrast enhancement
        if config.get("enhance_contrast", True):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

        # Adaptive thresholding
        if config.get("binarize", True):
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            return binary

        return gray

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Correct image rotation using moments."""
        coords = np.column_stack(np.where(image > 0))
        angle = cv2.minAreaRect(coords)[-1]

        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) < 0.5:  # Skip if nearly straight
            return image

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        return rotated

    def extract_text(
        self,
        image_bytes: bytes,
        languages: Optional[List[str]] = None,
        preprocessing: Optional[Dict] = None,
        extract_regions: bool = False,
    ) -> Dict:
        """
        Extract text with confidence scores and bounding boxes.
        """
        try:
            image = Image.open(io.BytesIO(image_bytes))

            # Validate image
            if image.format not in ["JPEG", "PNG", "TIFF", "BMP", "GIF"]:
                raise ValueError(f"Unsupported format: {image.format}")

            # Preprocess
            processed = self.preprocess_image(image, preprocessing)

            # OCR configuration
            lang = "+".join(languages or self.supported_languages)
            custom_config = r"--oem 3 --psm 6"

            if extract_regions:
                # Get detailed data including bounding boxes
                data = pytesseract.image_to_data(
                    processed,
                    lang=lang,
                    config=custom_config,
                    output_type=pytesseract.Output.DICT,
                )

                # Filter low confidence
                regions = []
                n_boxes = len(data["text"])
                for i in range(n_boxes):
                    conf = int(data["conf"][i])
                    if conf > 60:  # Confidence threshold
                        regions.append(
                            {
                                "text": data["text"][i],
                                "confidence": conf,
                                "bbox": {
                                    "x": data["left"][i],
                                    "y": data["top"][i],
                                    "width": data["width"][i],
                                    "height": data["height"][i],
                                },
                            }
                        )

                return {
                    "text": " ".join([r["text"] for r in regions]),
                    "regions": regions,
                    "confidence": (
                        sum(r["confidence"] for r in regions) / len(regions)
                        if regions
                        else 0
                    ),
                }
            else:
                # Simple text extraction
                text = pytesseract.image_to_string(
                    processed, lang=lang, config=custom_config
                )

                # Estimate confidence (approximate)
                osd = pytesseract.image_to_osd(
                    processed, output_type=pytesseract.Output.DICT
                )

                return {
                    "text": text.strip(),
                    "confidence": osd.get("orient_conf", 0),
                    "orientation": osd.get("orientation", 0),
                }

        except Exception as e:
            logger.error(f"OCR extraction failed: {e}", exc_info=True)
            raise OCRException(f"Text extraction failed: {str(e)}") from e


class OCRException(Exception):
    pass


# Singleton instance
ocr_engine = OCREngine()
