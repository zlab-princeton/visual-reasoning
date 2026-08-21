#!/usr/bin/env python3
"""
Minimal test for Gemini VLM + Nano-banana image generation API.

Tests:
  1. Gemini VLM text response (with image)
  2. Nano-banana image generation (with image + text prompt)

Usage:
    python test_gemini_api.py \
        --vlm_key YOUR_VLM_KEY \
        --gen_key YOUR_GEN_KEY \
        --image  inputs/example.png

    # Same key for both:
    python test_gemini_api.py --vlm_key TO_BE_FILLED_GEMINI_VLM_KEY --image inputs/example.png
"""

import argparse
import io
import sys
import time

from PIL import Image


def test_vlm(api_key: str, image: Image.Image, model: str = "gemini-3-flash-preview") -> bool:
    print(f"\n{'='*50}")
    print(f"TEST 1: Gemini VLM  ({model})")
    print(f"{'='*50}")
    try:
        from google import genai
        from google.genai import types as gt

        client = genai.Client(api_key=api_key)

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        img_part = gt.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")

        prompt = "Describe this image in one sentence."
        print(f"  model  : {model}")
        print(f"  prompt : {prompt!r}")
        print(f"  sending...", flush=True)

        t0 = time.monotonic()
        resp = client.models.generate_content(
            model=model,
            contents=[img_part, prompt],
            config=gt.GenerateContentConfig(
                max_output_tokens=256,
                temperature=0.1,
            ),
        )
        elapsed = time.monotonic() - t0

        text = resp.text or ""
        print(f"  ✓  response ({elapsed:.1f}s): {text[:200]!r}")
        return True

    except Exception as e:
        print(f"  ✗  FAILED: {e}")
        return False


def test_gen(api_key: str, image: Image.Image, model: str = "gemini-2.5-flash-image") -> bool:
    print(f"\n{'='*50}")
    print(f"TEST 2: Nano-banana image gen  ({model})")
    print(f"{'='*50}")
    try:
        from google import genai
        from google.genai import types as gt

        client = genai.Client(api_key=api_key)

        hint = "Add a bright red arrow pointing to the most prominent object in this image."
        print(f"  model  : {model}")
        print(f"  hint   : {hint!r}")
        print(f"  sending...", flush=True)

        t0 = time.monotonic()
        resp = client.models.generate_content(
            model=model,
            contents=[hint, image],
            config=gt.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
            ),
        )
        elapsed = time.monotonic() - t0

        # Extract image from response
        out_img = None
        for part in (getattr(resp, "parts", None) or []):
            inline = getattr(part, "inline_data", None)
            if inline is not None:
                data = getattr(inline, "data", None)
                if isinstance(data, (bytes, bytearray)):
                    out_img = Image.open(io.BytesIO(bytes(data))).convert("RGB")
                    break
            try:
                obj = part.as_image()
                if isinstance(obj, Image.Image):
                    out_img = obj.convert("RGB")
                    break
            except Exception:
                pass

        if out_img is not None:
            out_path = "/tmp/nano_banana_test_output.png"
            out_img.save(out_path)
            print(f"  ✓  got image ({elapsed:.1f}s): {out_img.size}  saved → {out_path}")
            return True
        else:
            # Check if we got text back instead (soft "no image" case)
            text_bits = [
                getattr(p, "text", "") for p in (getattr(resp, "parts", None) or [])
                if getattr(p, "text", None)
            ]
            print(f"  ✗  no image returned ({elapsed:.1f}s)")
            if text_bits:
                print(f"     text response: {str(text_bits)[:200]!r}")
                print(f"     (model returned text-only — may not support image output for this prompt)")
            return False

    except Exception as e:
        print(f"  ✗  FAILED: {e}")
        return False


def main():
    ap = argparse.ArgumentParser(description="Test Gemini VLM + Nano-banana APIs")
    ap.add_argument("--vlm_key", required=True, help="API key for Gemini VLM")
    ap.add_argument("--gen_key", default="",    help="API key for Nano-banana (default: same as --vlm_key)")
    ap.add_argument("--image",   default="",    help="Path to a test image (any PNG/JPG). "
                                                     "If not provided, a simple synthetic image is used.")
    ap.add_argument("--vlm_model", default="gemini-3-flash-preview")
    ap.add_argument("--gen_model", default="gemini-2.5-flash-image")
    args = ap.parse_args()

    gen_key = args.gen_key or args.vlm_key

    # Load or create test image
    if args.image:
        print(f"Loading image: {args.image}")
        img = Image.open(args.image).convert("RGB")
    else:
        print("No --image provided, using synthetic 256x256 test image")
        img = Image.new("RGB", (256, 256), color=(100, 149, 237))   # cornflower blue square
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        draw.rectangle([60, 60, 196, 196], fill=(255, 165, 0))      # orange rectangle inside
        draw.ellipse([90, 90, 166, 166], fill=(220, 20, 60))        # red circle inside that

    print(f"Image size: {img.size}")

    # Run tests
    vlm_ok = test_vlm(api_key=args.vlm_key, image=img, model=args.vlm_model)
    gen_ok = test_gen(api_key=gen_key,       image=img, model=args.gen_model)

    # Summary
    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    print(f"  Gemini VLM   : {'✓ PASS' if vlm_ok else '✗ FAIL'}")
    print(f"  Nano-banana  : {'✓ PASS' if gen_ok else '✗ FAIL'}")

    if not vlm_ok or not gen_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()