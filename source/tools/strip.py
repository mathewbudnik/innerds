# Put screenshots side by side for a quick look:  python3 tools/strip.py out.png a.png b.png c.png [--h 844]
import sys
from PIL import Image, ImageDraw

args = sys.argv[1:]
height = 844
if "--h" in args:
    i = args.index("--h")
    height = int(args[i + 1])
    del args[i : i + 2]
out, files = args[0], args[1:]
ims = []
for f in files:
    im = Image.open(f).convert("RGB")
    ims.append(im.resize((round(im.width * height / im.height), height), Image.LANCZOS))
gap = 12
sheet = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), height + 22), (60, 60, 66))
d = ImageDraw.Draw(sheet)
x = 0
for f, im in zip(files, ims):
    sheet.paste(im, (x, 22))
    d.text((x + 4, 5), f.split("/")[-1], fill=(235, 235, 235))
    x += im.width + gap
sheet.save(out)
print(out, sheet.size)
