# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Omniscan3D Trimmer desktop app.

Run from the repo root:
    python -m scripts.build_desktop
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files

ROOT = Path(SPECPATH).resolve().parent
ENTRY = ROOT / "scripts" / "desktop.py"
IS_DARWIN = sys.platform == "darwin"

datas = [
    (str(ROOT / "trimmer" / "assets"), str(Path("trimmer") / "assets")),
]
binaries = []
hiddenimports = [
    "trimmer",
    "trimmer.app",
    "trimmer.combine",
    "trimmer.contours",
    "trimmer.data",
    "trimmer.dataflash",
    "trimmer.dem",
    "trimmer.filters",
    "trimmer.geom",
    "trimmer.heave",
    "trimmer.launcher",
    "trimmer.paths",
    "trimmer.tides",
    "trimmer.timing",
    "trimmer.views",
    "scipy.signal",
    "dash.dcc",
    "dash.html",
    "dash.dash_table",
    "dash.dependencies",
    "plotly.graph_objects",
]

for pkg in (
    "dash",
    "plotly",
    "datashader",
    "pyarrow",
    "numba",
    "llvmlite",
    "flask",
    "PIL",
    "rasterio",
    "requests",
    "certifi",
):
    try:
        d, b, h = collect_all(pkg)
    except Exception:
        continue
    datas += d
    binaries += b
    hiddenimports += h

datas += collect_data_files("trimmer")

excludes = [
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "sphinx",
    "tkinter.test",
]

a = Analysis(
    [str(ENTRY)],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Omniscan3D Trimmer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=IS_DARWIN,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Omniscan3D Trimmer",
)

if IS_DARWIN:
    app = BUNDLE(
        coll,
        name="Omniscan3D Trimmer.app",
        icon=None,
        bundle_identifier="com.omniscan3d.trimmer",
        info_plist={
            "CFBundleName": "Omniscan3D Trimmer",
            "CFBundleDisplayName": "Omniscan3D Trimmer",
            "CFBundleShortVersionString": "1.0.0",
            "CFBundleVersion": "1.0.0",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
            "NSRequiresAquaSystemAppearance": False,
            "CFBundleDocumentTypes": [
                {
                    "CFBundleTypeName": "CSV file",
                    "CFBundleTypeRole": "Viewer",
                    "LSHandlerRank": "Alternate",
                    "CFBundleTypeExtensions": ["csv"],
                    "LSItemContentTypes": ["public.comma-separated-values-text"],
                }
            ],
        },
    )
