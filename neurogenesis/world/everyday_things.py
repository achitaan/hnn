"""
Everyday things with their pictures and how they usually feel, taste and sound.

The pictures come from the Noto Color Emoji font (SIL Open Font License 1.1), shrunk to 32x32
pixels by `python -m neurogenesis.world.everyday_things`, which needs Pillow and the font. Six
things of the older `EmbodiedWorld` that the font lacks are drawn as they are there (marked "=").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

PICTURES = Path(__file__).with_name("data") / "everyday_things.npz"
SIDE = 32

# word, character, size from 1 (tiny) to 6 (huge), and what is special about it
_THINGS = """
baby 👶 2 soft warm loud high wet
boy 👦 4 soft warm loud
girl 👧 4 soft warm loud high
man 👨 5 warm heavy loud low rough
woman 👩 5 soft warm heavy ringing
hand ✋ 1 soft warm smooth
foot 🦶 1 warm rough
ear 👂 1 soft warm smooth
eye 👁 1 wet soft warm
nose 👃 1 soft warm wet
mouth 👄 1 soft wet warm
tooth 🦷 1 hard smooth sharp wet
dog 🐕 3 soft warm loud low
cat 🐈 2 soft warm sharp high
horse 🐎 5 warm heavy low
cow 🐄 5 warm heavy loud low rough
pig 🐖 4 warm heavy loud high
sheep 🐑 4 soft warm springy
goat 🐐 4 rough warm sharp
rabbit 🐇 2 soft warm quiet springy
mouse 🐁 1 soft warm light high
elephant 🐘 6 rough warm heavy loud ringing
lion 🦁 5 warm sharp loud low
tiger 🐅 5 warm sharp loud low rough
bear 🐻 5 soft warm heavy sharp low
monkey 🐒 3 warm loud high crackling
giraffe 🦒 6 warm heavy quiet
kangaroo 🦘 4 warm soft springy
frog 🐸 1 wet cold smooth springy low
turtle 🐢 2 hard cold rough quiet
snake 🐍 3 smooth cold crackling
fish 🐟 2 wet cold smooth savory
whale 🐋 6 wet cold smooth heavy ringing
crab 🦀 2 hard wet sharp savory
octopus 🐙 3 wet soft sticky savory
duck 🦆 2 soft wet loud
chicken 🐔 2 soft warm loud high
owl 🦉 2 soft light low ringing
penguin 🐧 3 cold wet smooth
bee 🐝 1 light sharp warm crackling
butterfly 🦋 1 light soft quiet
ant 🐜 1 light hard quiet
spider 🕷 1 light rough quiet
snail 🐌 1 wet sticky hard quiet
apple 🍎 2 hard smooth sweet crunchy fruity
banana 🍌 2 soft smooth sweet fruity
orange_ 🍊 2 rough wet sweet sour fruity
lemon 🍋 2 rough wet sour fruity
strawberry 🍓 1 soft wet sweet fruity
grapes 🍇 2 soft wet sweet smooth fruity
pear 🍐 2 smooth sweet fruity
peach 🍑 2 soft wet sweet fruity
cherry 🍒 1 smooth wet sweet sour fruity
pineapple 🍍 3 rough sharp sweet sour fruity
watermelon 🍉 3 wet cold sweet heavy crunchy fruity
coconut 🥥 2 hard rough heavy sweet
carrot 🥕 2 hard sweet crunchy
corn 🌽 2 rough sweet crunchy savory
potato 🥔 2 hard rough savory
tomato 🍅 2 soft smooth wet sour savory
onion 🧅 2 smooth spicy crunchy
mushroom 🍄 1 soft light savory roasted
pepper 🌶 1 smooth spicy crunchy
bread 🍞 3 soft warm savory roasted
cheese 🧀 2 soft salty savory
egg 🥚 1 smooth savory
pizza 🍕 3 hot salty savory sticky
sandwich 🥪 2 soft savory salty
cake 🍰 2 soft sweet sticky
cookie 🍪 1 rough sweet crunchy roasted
chocolate 🍫 1 smooth hard sweet bitter
candy 🍬 1 hard sweet sticky light
honey 🍯 2 sweet sticky wet
popcorn 🍿 2 light salty crunchy rough
pretzel 🥨 1 hard salty crunchy roasted
milk 🥛 2 cold wet sweet smooth
coffee ☕ 2 hot wet bitter roasted
soup 🍲 3 hot wet salty savory
rice 🍚 2 warm soft sticky
ball ⚽ 2 smooth springy light
balloon 🎈 2 smooth light springy
kite 🪁 3 light smooth
doll 🪆 2 hard smooth
bear_toy 🧸 2 soft light springy
robot 🤖 3 hard cold heavy ringing
puzzle 🧩 1 smooth light hard
drum 🥁 3 hard loud low
guitar 🎸 4 hard smooth ringing loud
trumpet 🎺 3 hard cold ringing loud high
piano 🎹 5 hard heavy smooth ringing
bell 🔔 2 hard cold ringing loud high
book 📖 2 dry light quiet
pencil ✏ 1 sharp light
crayon 🖍 1 smooth light sticky
scissors ✂ 1 hard cold sharp
paper 📄 2 light smooth dry
car 🚗 5 hard heavy loud low
bus 🚌 6 hard heavy loud low
truck 🚚 6 hard heavy loud low crackling
train 🚂 6 hard heavy loud ringing hot
tractor 🚜 6 hard heavy loud low rough
bicycle 🚲 4 hard cold light
motorcycle 🏍 5 hard heavy loud hot
airplane ✈ 6 hard heavy loud smooth
helicopter 🚁 6 hard heavy loud crackling
rocket 🚀 6 hard heavy loud hot
boat ⛵ 6 hard wet heavy splashing
house 🏠 6 hard heavy warm quiet
castle 🏰 6 hard heavy rough cold
tent ⛺ 5 soft light rough
tree 🌳 6 rough hard heavy
flower 🌷 1 soft light fruity
sunflower 🌻 3 soft rough light
leaf 🍁 1 light dry crunchy
cactus 🌵 3 sharp dry rough
rose 🌹 1 soft sharp fruity
mountain ⛰ 6 hard rough heavy cold
sun ☀ 6 hot dry
moon 🌙 6 cold dry rough quiet
star ⭐ 6 hot dry quiet
cloud ☁ 6 wet soft light quiet
umbrella ☂ 3 smooth wet light
snowman ⛄ 4 cold wet soft
fire 🔥 3 hot dry loud crackling
ice 🧊 1 cold hard smooth wet
rock 🪨 3 hard rough heavy
wood 🪵 3 hard rough heavy dry
feather 🪶 1 soft light quiet
shell 🐚 1 hard rough splashing
hat 🎩 2 soft light dry
cap 🧢 2 soft light
shirt 👕 3 soft light
dress 👗 3 soft light smooth
pants 👖 3 rough light
sock 🧦 1 soft light springy
shoe 👟 2 rough springy
boot 👢 2 hard smooth
glove 🧤 1 soft warm springy
scarf 🧣 2 soft warm rough
glasses 👓 1 hard light smooth
crown 👑 2 hard heavy cold ringing
ring 💍 1 hard cold light ringing
watch ⌚ 1 hard light smooth crackling
bag 🎒 3 soft rough
chair 🪑 4 hard dry
couch 🛋 5 soft heavy springy
bed 🛏 5 soft heavy warm springy quiet
door 🚪 5 hard heavy smooth
bath 🛁 5 hard wet warm smooth splashing
toilet 🚽 4 hard cold wet splashing
broom 🧹 4 rough light dry
bucket 🪣 3 hard wet light
soap 🧼 1 smooth wet bitter
toothbrush 🪥 1 rough wet light
sponge 🧽 1 soft wet rough springy
basket 🧺 3 rough light dry
box 📦 3 dry light
key 🔑 1 hard cold ringing light
lock 🔒 1 hard cold heavy
lamp 💡 1 hot smooth light
candle 🕯 1 hot sticky quiet
clock ⏰ 2 hard loud ringing crackling
phone 📱 1 hard smooth ringing
camera 📷 2 hard smooth heavy
television 📺 4 hard heavy loud smooth
radio 📻 3 hard loud crackling
computer 💻 3 hard smooth warm
hammer 🔨 2 hard heavy loud
axe 🪓 3 hard heavy sharp
saw 🪚 3 hard sharp rough
ladder 🪜 5 hard light
spoon 🥄 1 hard smooth cold ringing
fork 🍴 1 hard sharp cold ringing
knife 🔪 1 hard sharp cold smooth
bowl 🥣 2 hard smooth warm
pan 🍳 3 hard hot heavy
bottle 🍼 2 smooth warm wet
present 🎁 3 smooth light dry
mint =mint 1 soft cold light bitter minty quiet
water =water 2 cold wet smooth splashing
snow =snow 2 cold wet soft light quiet
coin =coin 1 hard cold smooth loud ringing
pillow =pillow 3 soft smooth dry light quiet springy
chili =chili 1 smooth hot spicy crunchy
magnet 🧲 1 hard heavy cold sticky
"""

# What anybody would call the colour of these when they are as usual
_COLORS = """
red apple strawberry cherry tomato pepper chili car rose scarf bag balloon crayon octopus crab magnet
yellow lemon banana cheese bell key trumpet star moon sun sponge honey corn
green frog turtle snake pear tree cactus mint puzzle
blue fish whale bus umbrella ice cap shirt dress pants shoe glove couch bucket bowl water
orange orange carrot tiger
brown goat monkey teddy bear wood door box potato pretzel kangaroo boot chocolate bread cookie basket chair coffee
white sheep rabbit tooth paper snow snowman cloud pillow rice milk
pink pig soap mouth flower
purple grapes
grey elephant mouse rock
black hat ant spider
"""


@dataclass(frozen=True)
class Kind:
    word: str
    character: str
    size: int
    special: Tuple[str, ...]


def _read() -> Dict[str, Kind]:
    out = {}
    for line in _THINGS.split("\n"):
        if line:
            word, character, size, *special = line.split()
            word = {"orange_": "orange", "bear_toy": "teddy"}.get(word, word)
            out[word] = Kind(word, character, int(size), tuple(special))
    return out


KINDS: Dict[str, Kind] = _read()
USUAL_COLOR: Dict[str, str] = {
    word: line.split()[0] for line in _COLORS.strip().split("\n") for word in line.split()[1:]
}


def load_pictures() -> Dict[str, np.ndarray]:
    """RGBA, float, (32, 32, 4) for each word."""
    with np.load(PICTURES) as data:
        return {str(w): p.astype(np.float32) / 255.0 for w, p in zip(data["words"], data["pictures"])}


def draw(font: str = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf") -> None:
    from PIL import Image, ImageDraw, ImageFont
    from scipy.ndimage import binary_fill_holes

    from neurogenesis.world.sensory_world import _render_retinal_image

    face, pictures = ImageFont.truetype(font, 109), []
    for kind in KINDS.values():
        if kind.character[0] == "=":
            image = _render_retinal_image(kind.character[1:], variation=0.0)
            shown = binary_fill_holes(np.abs(image - image[0, 0]).max(axis=-1) > 0.02)
            canvas = Image.fromarray((np.dstack([image, shown]) * 255).round().astype(np.uint8), "RGBA")
        else:
            canvas = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
            ImageDraw.Draw(canvas).text((20, 20), kind.character, font=face, embedded_color=True)
        thing = canvas.crop(canvas.getbbox())
        side = max(thing.size)
        square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        square.paste(thing, ((side - thing.width) // 2, (side - thing.height) // 2))
        # Shrink with premultiplied colour, so that no dark rim appears
        rgba = np.asarray(square, np.float32) / 255.0
        rgba[..., :3] *= rgba[..., 3:]
        small = np.stack([
            np.asarray(Image.fromarray(rgba[..., c]).resize((SIDE, SIDE), Image.Resampling.BOX)) for c in range(4)
        ], axis=-1)
        small[..., :3] /= np.maximum(small[..., 3:], 1e-3)
        pictures.append((np.clip(small, 0, 1) * 255).round().astype(np.uint8))
    PICTURES.parent.mkdir(exist_ok=True)
    np.savez_compressed(PICTURES, words=np.array(list(KINDS)), pictures=np.array(pictures))


if __name__ == "__main__":
    draw()
