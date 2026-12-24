"""
Real words for testing whether the brain works out by itself what a new word means.

Each group lists words that mean about the same as a quality the brain can sense, judged by common
sense before any of them was looked up in the word list (DEV: 21 had been looked at). "none" are words
that mean no such quality, where it should ask. No lesson contains any of them.

DEV may be used for tuning. FINAL is a random half of the rest and only for reporting a finished change.
"""

from typing import Dict

DEV: Dict[str, str] = {
    "bitter": "acerbic",
    "blue": "navy sapphire",
    "bright": "dazzling gleaming glowing radiant shiny sparkling sunny",
    "brown": "beige bronze brownish chestnut hazel tan",
    "cold": "arctic chilled chilly frozen",
    "crunchy": "brittle crackling crisp crusty",
    "dry": "arid dehydrated parched rainless waterless",
    "edible": "digestible",
    "green": "emerald jade olive",
    "hard": "firm rigid stony tough",
    "hazard": "deadly hazardous poisonous risky toxic unsafe",
    "hot": "boiling fiery roasting scorching steaming tropical",
    "loud": "earsplitting roaring thunderous",
    "quiet": "hushed muffled mute noiseless still",
    "red": "bloodshot crimson maroon reddish scarlet vermilion",
    "rough": "craggy grainy gritty",
    "round": "curved globular oval spherical",
    "salty": "brackish saline salted",
    "savory": "appetizing tasty",
    "sharp": "pointy",
    "smooth": "even glossy polished satiny",
    "soft": "flabby pillowy squashy",
    "sour": "acid acidic tangy vinegary",
    "sweet": "candied honeyed sugary syrupy",
    "wet": "damp drenched moist rainy soaked soaking sodden soggy",
    "white": "chalky",
    "yellow": "canary golden saffron",
    "none": (
        "alive asleep cheap clever dead elastic electric famous female financial fragile fragrant furry gray happy "
        "historic hollow honest huge hungry jealous lazy likely local married missing pink polite portable pregnant "
        "rare recent sad short square striped stupid ugly useful useless wooden"
    ),
}

FINAL: Dict[str, str] = {
    "bitter": "acrid",
    "blue": "aqua azure bluish indigo turquoise",
    "bright": "brilliant glittering luminous vivid",
    "cold": "frigid frosty glacial wintry",
    "dry": "dried dusty",
    "edible": "comestible eatable",
    "green": "greenish leafy lime verdant",
    "hard": "rocky steely stiff unyielding",
    "hazard": "harmful perilous",
    "hot": "blazing heated sizzling torrid",
    "loud": "blaring booming deafening thundering",
    "quiet": "muted soundless",
    "red": "cherry rosy ruby ruddy",
    "rough": "abrasive bumpy coarse jagged rugged scaly scratchy uneven",
    "round": "bulbous circular rounded",
    "salty": "briny",
    "savory": "meaty",
    "sharp": "barbed keen pointed razor thorny",
    "smooth": "creamy silky sleek slick",
    "soft": "cushy downy mushy spongy squishy tender velvety",
    "sour": "lemony tart",
    "spicy": "peppery piquant zesty",
    "sweet": "sugared sweetened",
    "wet": "dripping humid muddy slimy watery",
    "white": "ivory milky pearly snowy whitish",
    "yellow": "amber blond mustard yellowish",
    "none": (
        "ancient angry annual automatic beautiful black brave broken busy clean common daily digital dirty empty "
        "expensive fat foreign hairy heavy invisible legal lonely magnetic male medical metallic military modern "
        "musical narrow new official old political poor popular possible private proud public purple religious rich "
        "rude shy sleepy smelly spotted sticky strange tall thin tiny tired transparent triangular young"
    ),
}
