#!/usr/bin/env python3
"""تنزيل نموذج العمق (MoGe-2 ONNX) مرة واحدة وتخزينه محلياً.

    python3 tools/fetch_model.py

يحاول المصادر بالترتيب (main ثم المراجعة المثبّتة ثم النسخة الصغيرة) ويضع
الملف في ~/.cache/moge2/model.onnx كي يعمل المسح فوراً بعد أي إعادة تشغيل.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    from scanner_engine.depth_moge2 import MoGe2Predictor, moge_cache_dir
    pred = MoGe2Predictor()
    print(f"مجلّد النموذج: {moge_cache_dir()}")
    try:
        path = pred._resolve_model_path()
    except Exception as exc:
        print("\n✗ تعذّر تنزيل النموذج:", exc)
        return 1
    mb = os.path.getsize(path) / (1024 * 1024)
    print(f"✓ النموذج جاهز: {path} ({mb:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
