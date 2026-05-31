from pathlib import Path

import cv2
import numpy as np


class SourceCheck:
    def __init__(self, output_path: str | None, target_frames: int = 6) -> None:
        self.output_path = Path(output_path) if output_path else None
        self.target_frames = target_frames
        self.frames = []
        self.saved = False

    def add(self, frame) -> None:
        if not self.output_path or self.saved:
            return
        if len(self.frames) < self.target_frames:
            self.frames.append(frame.copy())
        if len(self.frames) == self.target_frames:
            self.save()

    def save(self) -> None:
        if self.saved or not self.output_path or not self.frames:
            return

        thumbs = [cv2.resize(frame, (320, 240)) for frame in self.frames]
        rows = []
        for start in range(0, len(thumbs), 3):
            row = thumbs[start : start + 3]
            while len(row) < 3:
                row.append(np.zeros_like(thumbs[0]))
            rows.append(np.hstack(row))

        contact_sheet = np.vstack(rows)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.output_path), contact_sheet)
        self.saved = True
        print(f"source_check_saved={self.output_path}")
