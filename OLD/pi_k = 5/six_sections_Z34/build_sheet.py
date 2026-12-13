"""Export the verified 34-blade trial using the shared cascade drawing generator."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'six_sections_updated'))

from export_dxf import add_contour, read_verified_dxf, sample_curve
from cascade_sheet import export_cascade_sheet


if __name__ == '__main__':
    sections = json.loads((HERE/'sections.json').read_text(encoding='utf-8'))
    export_cascade_sheet(sections, HERE, add_contour, sample_curve, read_verified_dxf,
                         stem='ST_cascade_sheet_A1_Z34')
