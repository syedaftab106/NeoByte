"""Create the Reels thumbnail from the official NeoByte logo and launch copy."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
W, H = 1080, 1920
INK = (16, 16, 16)
PAPER = (246, 246, 243)
MUTED = (102, 102, 98)
LINE = (218, 218, 213)
WHITE = (255, 255, 255)
image = Image.new("RGB", (W, H), PAPER)
draw = ImageDraw.Draw(image)
regular = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 28)
medium = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 31)
small = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 17)
hero = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 86)
subhead = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 39)
body = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 24)
tag = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 29)

# Very light registration grid echoes the app's technical, monochrome identity.
for x in range(0, W, 48):
    for y in range(0, H, 48):
        draw.point((x, y), fill=(229, 229, 225))

logo = Image.open(ROOT / "assets" / "neobyte-full-light.png").convert("RGBA")
logo.thumbnail((380, 145), Image.Resampling.LANCZOS)
image.paste(logo, (82, 78), logo)
draw.text((997, 108), "JNNCE  /  SHIVAMOGGA", font=small, fill=MUTED, anchor="ra")
draw.line((82, 251, 998, 251), fill=LINE, width=2)
draw.text((84, 305), "A CAMPUS, REIMAGINED", font=small, fill=MUTED)
draw.text((80, 385), "Your campus,", font=hero, fill=INK)
draw.text((80, 485), "reimagined.", font=hero, fill=INK)
draw.text((84, 596), "One campus. Endless possibilities.", font=regular, fill=MUTED)

# Answer panel follows the real chat and evidence hierarchy visible in NeoByte.
draw.rounded_rectangle((72, 704, 1008, 1140), radius=24, fill=WHITE, outline=LINE, width=2)
draw.text((116, 756), "YOU  /  TEXT ASSISTANT", font=small, fill=MUTED)
draw.text((116, 806), "What laboratories are available in EEE?", font=medium, fill=INK)
draw.line((116, 852, 960, 852), fill=LINE, width=2)
draw.text((116, 887), "NEO  /  GROUNDED ANSWER", font=small, fill=MUTED)
draw.text((116, 941), "EEE laboratories at JNNCE", font=subhead, fill=INK)
answers = ["Basic Electrical · Machines I & II · Electronics", "Control Systems · Power Electronics · Simulation", "Microcontrollers · DSP · High Voltage" ]
for i, line in enumerate(answers):
    draw.text((118, 1002 + 38 * i), "•", font=body, fill=INK)
    draw.text((148, 1005 + 38 * i), line, font=body, fill=INK)
draw.rounded_rectangle((116, 1110, 964, 1118), radius=4, fill=INK)

# Two product cards are arranged on a portrait-safe grid.
cards = [(72, 1193, 464, "01  /  ADMISSIONS", "Plan with Neo", "A route-aware checklist\nwith official sources."),
         (560, 1193, 448, "02  /  DEPARTMENTS", "Explore EEE", "People, laboratories,\nresearch & student life.")]
for x, y, width, eyebrow, title, description in cards:
    draw.rounded_rectangle((x, y, x + width, y + 252), radius=22, fill=(250, 250, 248), outline=LINE, width=2)
    draw.text((x + 28, y + 31), eyebrow, font=small, fill=MUTED)
    draw.text((x + 28, y + 83), title, font=subhead, fill=INK)
    for j, line in enumerate(description.split("\n")):
        draw.text((x + 28, y + 147 + j * 35), line, font=body, fill=MUTED)

draw.rounded_rectangle((72, 1524, 1008, 1772), radius=22, fill=INK)
draw.text((116, 1592), "TEXT  ·  VOICE  ·  SOURCE-LINKED", font=small, fill=(196, 196, 190))
draw.text((116, 1654), "Built for every campus question.", font=tag, fill=WHITE)
draw.text((116, 1716), "Built for JNNCE", font=body, fill=(190, 190, 185))
draw.line((82, 1825, 998, 1825), fill=LINE, width=2)
draw.text((82, 1861), "NEOBYTE", font=small, fill=MUTED)
draw.text((998, 1861), "JAWAHARLAL NEHRU NATIONAL COLLEGE OF ENGINEERING", font=small, fill=MUTED, anchor="ra")

image.save(ROOT / "NeoByte_Promotional_Thumbnail.png", optimize=True)
