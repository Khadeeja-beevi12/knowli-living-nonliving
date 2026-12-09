"""
Make the QR code for the science-kit manual.

    python make_qr.py https://your-public-url/app
    python make_qr.py https://your-public-url/app --out reports/qr_code.png
"""
import argparse

import qrcode
from qrcode.constants import ERROR_CORRECT_H

from knowli import config
from knowli.images import hero_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", help="public address of the app, e.g. https://knowli.example.com/app")
    ap.add_argument("--out", default=str(config.REPORT_DIR / "qr_code.png"))
    args = ap.parse_args()

    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=14, border=4)
    qr.add_data(args.url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#E65100", back_color="white").convert("RGB")

    heroes = hero_images()
    if heroes:                                   # small Knowli Hero face in the middle
        side = img.size[0] // 5
        logo = heroes["boy_img"].resize((side, side))
        img.paste(logo, ((img.size[0] - side) // 2, (img.size[1] - side) // 2))

    config.REPORT_DIR.mkdir(exist_ok=True)
    img.save(args.out)
    print("QR code for %s saved to %s" % (args.url, args.out))


if __name__ == "__main__":
    main()
