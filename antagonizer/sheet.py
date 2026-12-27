import sys, glob
from PIL import Image
pat, out, cols = sys.argv[1], sys.argv[2], int(sys.argv[3])
fs = sorted(glob.glob(pat)); ims = [Image.open(f).convert("RGB").resize((640, 360)) for f in fs]
rows = -(-len(ims) // cols); S = Image.new("RGB", (640 * cols, 360 * rows))
for k, im in enumerate(ims): S.paste(im, ((k % cols) * 640, (k // cols) * 360))
S.save(out, quality=88)
