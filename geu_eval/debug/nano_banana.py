import os

from google import genai
from io import BytesIO
from PIL import Image

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
model = "gemini-2.5-flash-image"

hint = "Generate a single helper image that clarifies the relationships across all provided images."

imgs = [
    Image.open("${DATA_ROOT:-data/processed}/EMMA_CHEMISTRY/test/images/04b41ff09bf12df9__img00.png").convert("RGB"),
    Image.open("${DATA_ROOT:-data/processed}/EMMA_CHEMISTRY/test/images/04b41ff09bf12df9__img01.png").convert("RGB"),
    Image.open("${DATA_ROOT:-data/processed}/EMMA_CHEMISTRY/test/images/04b41ff09bf12df9__img02.png").convert("RGB"),
]

resp = client.models.generate_content(
    model=model,
    contents=[hint, *imgs],   # <-- text + multiple images
)


def part_inline_image_to_pil(part) -> Image.Image:
    """
    Extract image bytes from a response Part and return a PIL image.
    Works even when part.as_image() returns google.genai.types.Image with no .data.
    """
    inline = getattr(part, "inline_data", None)
    if inline is None:
        raise TypeError("Part has no inline_data")

    data = getattr(inline, "data", None)
    if data is None:
        # sometimes inline_data may be dict-like
        try:
            data = inline.get("data", None)
        except Exception:
            data = None

    if data is None:
        raise TypeError(f"inline_data has no .data; inline_data type={type(inline)}")

    return Image.open(BytesIO(data)).convert("RGB")

print(f"Response: {resp}")
for part in (getattr(resp, "parts", None) or []):
    if getattr(part, "inline_data", None) is not None:
        img = part_inline_image_to_pil(part)
        img.save("helper.png")
        print(f'Type of img: {type(img)}')
        print("saved helper.png")
    if getattr(part, "text", None) is not None:
        print(f"Text part: {part.text}")
    break
else:
    raise RuntimeError("No image part returned.")
