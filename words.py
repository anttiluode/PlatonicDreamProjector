"""Word bank for the dream projector.

Concrete, drawable nouns, because the receiver is an image generator. The
paper's own bank was 13,369 WordNet words; this one is smaller and biased
towards things SDXL can draw. Only words that are ONE leading-space token in
the language model's tokenizer are kept (the paper's eligibility rule), so a
word's J-lens vector is a single readout row pulled back, not a guess.

You can pass your own list with --words my_words.txt (one word per line).
"""

BANK = """
dog cat horse cow pig sheep goat rabbit mouse rat bear wolf fox deer elephant
lion tiger zebra giraffe monkey gorilla camel kangaroo koala panda whale
dolphin shark fish octopus crab lobster shrimp jellyfish turtle frog snake
lizard crocodile dinosaur dragon bird eagle owl parrot penguin duck goose
swan chicken rooster crow pigeon flamingo peacock butterfly bee ant spider
beetle snail worm bat squirrel hedgehog otter seal walrus moose bison
tree flower rose tulip sunflower daisy lily cactus fern moss grass leaf
mushroom forest jungle garden meadow field vine bush oak pine palm bamboo
apple banana orange lemon cherry grape strawberry pear peach plum melon
pineapple coconut tomato potato carrot onion garlic pepper corn cabbage
lettuce cucumber pumpkin bread cake pie cookie pizza burger sandwich soup
cheese egg butter honey chocolate candy coffee tea wine beer milk juice
water ice snow rain cloud storm thunder lightning fog rainbow sun moon
star planet comet galaxy sky ocean sea lake river stream waterfall pond
island beach desert mountain hill valley canyon cave volcano glacier cliff
rock stone sand mud dust fire smoke flame ash lava crystal diamond gold
silver iron copper glass mirror window door wall floor roof ceiling stairs
house cabin castle palace tower church temple bridge road street city
village farm barn factory station airport harbor lighthouse prison school
library museum hospital hotel kitchen bedroom bathroom garage attic
basement table chair bed sofa desk shelf cabinet wardrobe lamp candle
clock watch phone computer keyboard television radio camera telescope
microscope robot machine engine wheel car truck bus train tram bicycle
motorcycle boat ship submarine yacht canoe airplane helicopter rocket
balloon kite umbrella hat helmet crown mask glove shoe boot sock shirt
dress coat jacket scarf belt ring necklace bracelet bag basket box
bottle cup mug bowl plate spoon fork knife pot pan kettle oven fridge
microwave sink bucket ladder hammer saw drill axe shovel rope chain
key lock wire cable pipe hose brush broom paint pencil pen paper book
newspaper letter map globe flag coin money ticket card envelope gift
toy doll ball puzzle drum guitar piano violin trumpet flute harp bell
skull bone feather shell egg nest web cage fence gate tent flag statue
painting sculpture fountain bench swing slide carousel tunnel well
ruin pyramid sphinx windmill chimney anchor sail compass sword shield
bow arrow cannon tank armor knight king queen soldier sailor pirate
wizard witch ghost angel demon giant fairy mermaid monster alien
baby child boy girl woman man farmer doctor nurse chef artist dancer
musician teacher student priest monk clown
"""


def load_bank(path=None):
    if path:
        with open(path, encoding="utf-8") as f:
            words = [w.strip().lower() for w in f if w.strip()]
    else:
        words = BANK.split()
    seen, out = set(), []
    for w in words:
        if w.isalpha() and len(w) >= 3 and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def single_token_words(words, tokenizer):
    """Keep words that are a single ' word' token; return (words, token_ids)."""
    keep, ids = [], []
    for w in words:
        t = tokenizer.encode(" " + w, add_special_tokens=False)
        if len(t) == 1:
            keep.append(w)
            ids.append(t[0])
    return keep, ids
