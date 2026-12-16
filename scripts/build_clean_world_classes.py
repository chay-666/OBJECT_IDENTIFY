"""
Builds a curated, high-precision real-world class taxonomy for YOLO-World (2,500 - 3,000 tangible real-world classes)
without synthetic combinatorial junk (e.g. 'cardboard mat', 'fabric helmet', 'concrete box') or obscure vehicle model codes ('MAN TGM').
"""
import os
import sys
import torch
from ultralytics import YOLO

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def generate_class_list():
    classes = set()
    
    def add(*items):
        for item in items:
            item = item.strip().lower()
            if item and len(item) > 1:
                classes.add(item)

    # 1. PEOPLE, GENDER & DEMOGRAPHICS (Male / Female identification, whole person - No body fragments like head, hands, legs)
    add(
        "person", "human", "male", "female", "baby"
    )

    # 2. CLOTHING, FOOTWEAR & FASHION ACCESSORIES
    add(
        "clothing", "clothes", "outfit", "attire", "dress", "white dress", "black dress", "evening dress",
        "cocktail dress", "maxi dress", "sundress", "frock", "gown", "saree", "salwar", "salwar kameez",
        "kurta", "kurti", "lehenga", "dupatta", "skirt", "mini skirt", "midi skirt",
        "shirt", "formal shirt", "dress shirt", "casual shirt", "t-shirt", "polo shirt", "blouse",
        "top", "tank top", "crop top", "sweater", "cardigan", "pullover", "hoodie", "sweatshirt",
        "suit", "business suit", "blazer", "jacket", "formal jacket", "coat", "overcoat", "trench coat",
        "leather jacket", "denim jacket", "bomber jacket", "windbreaker", "winter jacket", "down jacket",
        "vest", "waistcoat", "pants", "trousers", "formal pants", "jeans", "blue jeans", "denim pants",
        "shorts", "sweatpants", "joggers", "leggings", "cargo pants", "track pants", "tights",
        "shoes", "footwear", "sneakers", "running shoes", "sports shoes", "leather shoes", "formal shoes",
        "dress shoes", "boots", "ankle boots", "leather boots", "sandals", "strappy sandals",
        "flip-flops", "slippers", "slides", "high heels", "stiletto heels", "wedges", "loafers", "moccasins",
        "socks", "stockings",
        "eyeglasses", "glasses", "spectacles", "reading glasses", "sunglasses", "goggles", "safety glasses",
        "watch", "wristwatch", "smartwatch", "digital watch", "analog watch",
        "belt", "leather belt", "tie", "necktie", "bow tie", "scarf", "muffler", "shawl", "stole",
        "gloves", "leather gloves", "winter gloves", "mittens",
        "hat", "cap", "baseball cap", "sun hat", "beanie", "fedora", "cowboy hat", "beret",
        "helmet", "motorcycle helmet", "bicycle helmet", "safety helmet", "hard hat",
        "necklace", "chain", "gold chain", "pendant", "bracelet", "bangle", "wristband", "ring",
        "gold ring", "earrings", "stud earrings", "jewelry", "anklet", "brooch",
        "backpack", "school bag", "college bag", "handbag", "ladies purse", "purse", "shoulder bag",
        "tote bag", "clutch", "crossbody bag", "wallet", "leather wallet", "money purse",
        "suitcase", "trolley bag", "luggage", "travel bag", "duffel bag", "briefcase",
        "umbrella", "rain umbrella"
    )

    # 3. ELECTRONICS, GADGETS, COMPUTING & POWER
    add(
        "mobile phone", "smartphone", "cell phone", "phone", "iphone", "android phone", "telephone",
        "landline phone", "cordless phone", "tablet", "ipad", "android tablet", "graphics tablet",
        "laptop", "notebook computer", "macbook", "computer", "desktop computer", "pc", "all-in-one pc",
        "cpu cabinet", "computer case", "monitor", "computer monitor", "lcd monitor", "display screen",
        "keyboard", "computer keyboard", "wireless keyboard", "mechanical keyboard",
        "mouse", "computer mouse", "wireless mouse", "gaming mouse", "mousepad",
        "headphones", "over-ear headphones", "wireless headphones", "earphones", "earbuds", "airpods",
        "headset", "gaming headset", "speaker", "bluetooth speaker", "portable speaker", "soundbar",
        "home theatre", "subwoofer", "microphone", "mic", "collar mic", "studio microphone",
        "television", "tv", "smart tv", "led tv", "oled tv", "flat screen tv", "remote", "remote control",
        "tv remote", "ac remote", "camera", "digital camera", "dslr camera", "mirrorless camera",
        "action camera", "webcam", "security camera", "cctv camera", "dashcam", "tripod", "camera stand",
        "selfie stick", "gimbal", "projector", "video projector", "printer", "inkjet printer",
        "laser printer", "scanner", "flatbed scanner", "photocopier", "barcode scanner",
        "charger", "phone charger", "mobile charger", "laptop charger", "fast charger", "wireless charger",
        "power bank", "portable charger", "cable", "usb cable", "charging cable", "type c cable",
        "lightning cable", "hdmi cable", "power cord", "wire", "electrical wire", "extension cord",
        "extension board", "spike guard", "adapter", "power adapter", "power supply", "plug",
        "electrical plug", "socket", "power socket", "wall socket", "electrical socket", "switch",
        "light switch", "electrical switch", "switchboard", "stabiliser", "voltage stabilizer",
        "ups", "inverter", "battery", "car battery", "aa battery", "aaa battery", "rechargeable battery",
        "router", "wifi router", "modem", "hard drive", "external hard drive", "ssd", "usb flash drive",
        "pen drive", "memory card", "sd card"
    )

    # 4. APPLIANCES & CLIMATE CONTROL
    add(
        "air conditioner", "ac", "ac indoor unit", "ac outdoor unit", "split ac", "window ac",
        "ceiling fan", "table fan", "standing fan", "pedestal fan", "exhaust fan", "wall fan", "air cooler",
        "desert cooler", "heater", "room heater", "oil heater", "radiator", "water heater", "geyser",
        "refrigerator", "fridge", "double door fridge", "freezer", "deep freezer", "washing machine",
        "front load washing machine", "top load washing machine", "clothes dryer", "spin dryer",
        "microwave", "microwave oven", "convection microwave", "oven", "otg oven", "baking oven",
        "toaster", "pop-up toaster", "sandwich maker", "electric kettle", "kettle", "tea kettle",
        "blender", "hand blender", "mixer grinder", "mixie", "food processor", "juicer", "cold press juicer",
        "coffee maker", "coffee machine", "espresso machine", "water purifier", "ro water purifier",
        "water dispenser", "water cooler", "iron", "clothes iron", "steam iron", "vacuum cleaner",
        "robot vacuum", "hair dryer", "hair straightener", "hair curler", "trimmer", "electric shaver",
        "electric stove", "induction stove", "gas stove", "gas burner", "chimney", "kitchen chimney",
        "air fryer", "rice cooker", "slow cooker", "dish washer"
    )

    # 5. FURNITURE & INTERIOR DECOR
    add(
        "chair", "armchair", "easy chair", "office chair", "desk chair", "executive chair", "swivel chair",
        "dining chair", "wooden chair", "plastic chair", "metal chair", "rocking chair", "folding chair",
        "stool", "wooden stool", "plastic stool", "bar stool", "footstool", "bench", "wooden bench",
        "sofa", "couch", "leather sofa", "fabric sofa", "settee", "loveseat", "sectional sofa", "sofa bed",
        "recliner", "cushion", "sofa cushion", "pillow", "bed pillow", "bolster", "throw pillow",
        "table", "dining table", "coffee table", "study table", "tea table", "side table", "center table",
        "bedside table", "nightstand", "desk", "office desk", "computer desk", "workstation",
        "reception desk", "dressing table", "vanity table",
        "bed", "double bed", "single bed", "king bed", "queen bed", "bunk bed", "wooden bed", "metal bed",
        "mattress", "spring mattress", "foam mattress", "bedsheet", "bed cover", "blanket", "quilt",
        "duvet", "comforter", "bedspread",
        "wardrobe", "wooden wardrobe", "cupboard", "closet", "cabinet", "kitchen cabinet", "crockery cabinet",
        "shelf", "bookshelf", "wall shelf", "display shelf", "rack", "shoe rack", "storage rack",
        "drawer", "chest of drawers", "sideboard", "credenza", "showcase", "tv unit", "tv stand",
        "curtains", "window curtains", "door curtains", "drapes", "blinds", "window blinds", "roller blinds",
        "carpet", "area rug", "rug", "mat", "floor mat", "doormat", "bath mat", "yoga mat", "welcome mat",
        "mirror", "wall mirror", "full length mirror", "dressing mirror", "bathroom mirror",
        "clock", "wall clock", "digital clock", "analog clock", "alarm clock", "table clock",
        "lamp", "table lamp", "desk lamp", "bedside lamp", "floor lamp", "standing lamp", "ceiling light",
        "hanging lamp", "chandelier", "tube light", "led tube light", "led bulb", "bulb", "light fixture",
        "wall light", "spotlight", "downlight", "lantern", "candle", "candle holder", "candelabra",
        "painting", "wall painting", "canvas painting", "oil painting", "framed painting", "drawing",
        "sketch", "photo frame", "picture frame", "family photo frame", "poster", "wall poster",
        "wall art", "wall decal", "wall hanging", "sculpture", "statue", "idol", "figurine", "vase",
        "flower vase", "glass vase", "ceramic vase", "plant pot", "flower pot", "indoor plant",
        "potted plant", "artificial plant", "artificial flower", "bonsai plant"
    )

    # 6. ARCHITECTURE, BUILDING & ROOM STRUCTURES
    add(
        "door", "wooden door", "glass door", "main door", "bedroom door", "bathroom door", "sliding door",
        "folding door", "door frame", "door handle", "door knob", "door lock", "door latch", "door hinge",
        "gate", "iron gate", "main gate", "sliding gate", "metal gate",
        "window", "glass window", "sliding window", "french window", "window frame", "window pane",
        "window sill", "grill", "window grill", "iron grill", "safety grill", "balcony grill",
        "railing", "balcony railing", "staircase railing", "metal railing", "glass railing",
        "staircase", "stairs", "flight of stairs", "steps", "stair step",
        "floor", "tiled floor", "marble floor", "granite floor", "wooden floor", "concrete floor",
        "ceiling", "false ceiling", "pop ceiling", "roof", "rooftop", "terrace", "balcony", "verandah",
        "porch", "patio", "deck", "corridor", "hallway", "passageway", "lobby", "foyer",
        "wall", "brick wall", "concrete wall", "painted wall", "accent wall", "partition wall",
        "pillar", "column", "beam", "arch", "archway", "fireplace", "chimney",
        "elevator", "lift", "elevator door", "escalator",
        "iron rod", "steel rod", "metal pipe", "pvc pipe", "water pipe", "drainage pipe", "conduit",
        "vent", "air vent", "ac duct", "exhaust duct"
    )

    # 7. VEHICLES & TRANSPORTATION
    add(
        "vehicle", "motor vehicle", "automobile", "car", "sedan", "hatchback", "suv", "compact suv",
        "coupe", "convertible", "station wagon", "minivan", "van", "passenger van", "cargo van",
        "pickup truck", "taxi", "cab", "police car", "patrol car", "ambulance", "emergency vehicle",
        "motor bike", "scooter", "electric bike", "commuter bike", "sports bike", "naked bike", "super bike",
        "bicycle", "cycle", "tricycle", "trike",
        "auto rickshaw", "three wheeler", "auto", "cng auto", "rickshaw", "cycle rickshaw",
        "e-rickshaw", "electric rickshaw", "pedicab",
        "bus", "city bus", "public bus", "school bus", "tourist bus", "minibus", "volvo bus",
        "double decker bus", "electric bus",
        "truck", "lorry", "commercial truck", "dump truck", "tipper truck", "delivery truck",
        "box truck", "semi truck", "trailer truck", "container truck", "tanker truck", "water tanker",
        "oil tanker", "fuel tanker", "garbage truck", "fire truck", "fire engine", "tow truck",
        "flatbed truck",
        "train", "passenger train", "express train", "metro train", "subway train", "bullet train",
        "freight train", "goods train", "locomotive", "diesel locomotive", "electric locomotive",
        "train carriage", "train compartment", "train engine", "tram", "streetcar", "monorail",
        "airplane", "aeroplane", "passenger airplane", "commercial airplane", "cargo airplane",
        "fighter jet", "jet fighter", "military aircraft", "private jet", "propeller plane",
        "helicopter", "drone", "quadcopter", "hot air balloon", "rocket", "spacecraft",
        "boat", "motorboat", "speedboat", "sailboat", "yacht", "luxury yacht", "ferry", "ferry boat",
        "ship", "cruise ship", "cargo ship", "container ship", "fishing boat", "trawler", "rowboat",
        "canoe", "kayak", "inflatable boat", "lifeboat", "jet ski", "submarine", "barge", "tugboat",
        "tractor", "farm tractor", "excavator", "jcb", "bulldozer", "crane", "mobile crane",
        "tower crane", "forklift", "road roller", "cement mixer", "transit mixer", "combine harvester",
        "backhoe loader", "wheelchair", "electric wheelchair", "golf cart", "stroller", "baby stroller",
        "pram", "skateboard", "roller skates", "hoverboard", "segway"
    )

    # 8. STREET, TRAFFIC, ROADS & URBAN INFRASTRUCTURE
    add(
        "road", "street", "highway", "expressway", "lane", "alley", "avenue", "boulevard",
        "intersection", "crossroads", "traffic junction", "roundabout", "traffic circle",
        "pedestrian crossing", "zebra crossing", "crosswalk", "sidewalk", "pavement", "footpath",
        "curb", "curbstone", "road divider", "median barrier", "speed breaker", "speed bump",
        "traffic light", "traffic signal", "red light", "green light", "yellow light",
        "traffic sign", "stop sign", "speed limit sign", "no parking sign", "one way sign",
        "yield sign", "warning sign", "direction sign", "street sign", "road sign", "milestone",
        "billboard", "hoarding", "advertisement board", "banner", "signboard", "shop signboard",
        "name board", "direction board",
        "street light", "lamp post", "utility pole", "electric pole", "telegraph pole", "transmission tower",
        "fire hydrant", "trash can", "garbage bin", "dustbin", "public dustbin", "recycling bin",
        "waste bin", "park bench", "public bench", "bus stop", "bus shelter", "bus station",
        "railway station", "metro station", "airport terminal", "parking meter", "toll booth",
        "toll plaza", "bollard", "traffic cone", "safety cone", "barricade", "police barricade",
        "manhole", "manhole cover", "drain", "drainage grate", "storm drain", "gutter",
        "fence", "picket fence", "wire fence", "chain link fence", "barbed wire fence", "metal fence",
        "wooden fence", "compound wall", "boundary wall",
        "bridge", "road bridge", "flyover", "overpass", "foot overbridge", "underpass", "subway",
        "tunnel", "railway track", "railroad track", "railway platform", "railway crossing"
    )

    # 9. DAILY HOUSEHOLD, KITCHEN, UTENSILS & HYGIENE
    add(
        "keys", "key", "keychain", "car key", "house key", "padlock", "lock", "combination lock",
        "room spray", "air freshener", "perfume", "perfume bottle", "deodorant", "body spray",
        "spray bottle", "mister", "sanitizer", "hand sanitizer", "soap", "soap bar", "liquid soap",
        "hand wash", "shampoo", "shampoo bottle", "conditioner", "body wash", "face wash", "lotion",
        "body lotion", "moisturizer", "cream", "sunscreen", "toothpaste", "toothbrush", "electric toothbrush",
        "mouthwash", "dental floss", "hairbrush", "comb", "pocket comb", "hair pin", "hair clip",
        "rubber band", "hair tie", "scrunchie", "razor", "shaving razor", "safety razor", "shaving cream",
        "shaving brush", "aftershave",
        "towel", "bath towel", "face towel", "hand towel", "microfiber towel", "tissue", "tissue paper",
        "tissue box", "tissue roll", "wet wipes", "toilet paper", "toilet roll", "napkin", "paper napkin",
        "paper towel", "kitchen towel",
        "cover", "mobile cover", "phone case", "mobile case", "tablet case", "laptop sleeve",
        "laptop cover", "protective cover", "dust cover", "cloth cover", "plastic cover", "tarpaulin",
        "cup", "coffee cup", "tea cup", "teacup", "saucer", "cup and saucer", "mug", "coffee mug",
        "ceramic mug", "beer mug", "glass", "drinking glass", "water glass", "wine glass",
        "champagne glass", "tumbler", "steel tumbler", "bottle", "water bottle", "plastic bottle",
        "glass bottle", "steel bottle", "thermos", "thermos flask", "flask", "sports bottle",
        "plate", "dinner plate", "quarter plate", "ceramic plate", "steel plate", "plastic plate",
        "paper plate", "dish", "serving dish", "platter", "bowl", "soup bowl", "salad bowl",
        "mixing bowl", "cereal bowl", "serving bowl", "katori",
        "spoon", "tablespoon", "teaspoon", "soup spoon", "dessert spoon", "fork", "dinner fork",
        "salad fork", "knife", "butter knife", "table knife", "kitchen knife", "chef knife",
        "utility knife", "cleaver", "bread knife", "paring knife", "chopsticks", "straw", "drinking straw",
        "tray", "serving tray", "wooden tray", "plastic tray", "steel tray", "coaster", "tea coaster",
        "pot", "cooking pot", "stock pot", "saucepot", "handi", "pan", "frying pan", "saucepan",
        "nonstick pan", "cast iron skillet", "skillet", "wok", "kadai", "pressure cooker", "cooker",
        "tava", "flat pan", "griddle", "cutting board", "chopping board", "wooden cutting board",
        "plastic cutting board", "spatula", "wooden spatula", "silicone spatula", "ladle", "soup ladle",
        "tongs", "kitchen tongs", "whisk", "egg whisk", "peeler", "potato peeler", "grater",
        "cheese grater", "strainer", "tea strainer", "sieve", "colander", "pasta strainer",
        "can opener", "bottle opener", "corkscrew", "measuring cup", "measuring spoons", "mortar and pestle",
        "spice box", "masala dabba", "masala box", "salt shaker", "pepper shaker", "oil dispenser",
        "oil bottle", "jar", "glass jar", "mason jar", "plastic jar", "spice jar", "storage jar",
        "plastic container", "food container", "tupperware container", "lunch box", "tiffin box",
        "lunch bag", "ice tray", "bucket", "plastic bucket", "metal bucket", "bath mug", "water mug",
        "basin", "wash basin", "bathroom sink", "sink", "kitchen sink", "faucet", "water tap", "tap",
        "shower", "shower head", "hand shower", "bathtub", "toilet", "toilet commode", "toilet seat",
        "flush tank", "bidet", "bidet spray", "health faucet",
        "dustpan", "broom", "soft broom", "floor broom", "mop", "floor mop", "spin mop", "floor wiper",
        "cleaning brush", "toilet brush", "sponge", "cleaning sponge", "scrubber", "dish scrubber",
        "steel wool", "cleaning cloth", "rag", "duster", "feather duster", "ironing board",
        "clothes hanger", "hanger", "plastic hanger", "wooden hanger", "clothes peg", "cloth clip",
        "laundry basket", "clothes basket", "drying rack", "clothes drying rack"
    )

    # 10. OFFICE, STATIONERY, TOOLS, HARDWARE & WORKSPACE
    add(
        "paper book", "printed book", "hardcover book", "paperback book", "textbook", "novel", "dictionary", "encyclopedia",
        "notebook", "spiral notebook", "diary", "journal", "planner", "notepad", "sticky notes",
        "post-it notes", "magazine", "fashion magazine", "newspaper", "daily newspaper",
        "paper", "sheet of paper", "a4 sheet", "printer paper", "document", "contract", "certificate",
        "file", "office file", "folder", "document folder", "binder", "ring binder", "envelope",
        "letter", "card", "greeting card", "postcard", "id card", "identity card", "badge",
        "credit card", "debit card", "atm card", "smart card", "business card", "visiting card",
        "passport", "boarding pass", "ticket", "cinema ticket", "bus ticket", "train ticket",
        "pen", "ballpoint pen", "gel pen", "rollerball pen", "fountain pen", "ink pen",
        "pencil", "wooden pencil", "mechanical pencil", "lead pencil", "colored pencil", "crayon",
        "marker", "permanent marker", "whiteboard marker", "highlighter", "sketch pen",
        "eraser", "rubber", "sharpener", "pencil sharpener", "ruler", "scale", "measuring ruler",
        "scissors", "paper scissors", "craft scissors", "glue", "glue stick", "liquid glue",
        "fevicol", "tape", "adhesive tape", "scotch tape", "duct tape", "masking tape", "double sided tape",
        "stapler", "staple remover", "staples", "paper clip", "gem clip", "binder clip", "bulldog clip",
        "push pin", "thumbtack", "board pin", "punching machine", "hole punch", "calculator",
        "scientific calculator", "paper shredder", "stamp", "rubber stamp", "ink pad", "whiteboard",
        "chalkboard", "blackboard", "bulletin board", "notice board", "pin board",
        "hammer", "claw hammer", "ball peen hammer", "mallet", "screwdriver", "flathead screwdriver",
        "phillips screwdriver", "precision screwdriver", "wrench", "adjustable wrench", "monkey wrench",
        "spanner", "ring spanner", "socket wrench", "allen key", "hex key", "pliers", "combination pliers",
        "needle nose pliers", "wire stripper", "wire cutter", "pipe wrench",
        "drill", "power drill", "cordless drill", "drill bit", "saw", "handsaw", "hacksaw",
        "wood saw", "circular saw", "tape measure", "measuring tape", "spirit level", "level",
        "utility knife", "box cutter", "cutter", "tool box", "toolbox", "tool set", "tool bag",
        "ladder", "step ladder", "aluminum ladder", "folding ladder", "wheelbarrow", "shovel",
        "spade", "rake", "garden rake", "hoe", "trowel", "garden trowel", "pruning shears",
        "gardening scissors", "watering can", "garden hose", "hose pipe", "flashlight", "torch",
        "led torch", "emergency light", "lantern",
        "safety pin", "needle", "sewing needle", "thread", "sewing thread", "thread spool",
        "zipper", "button", "shirt button", "velcro",
        "text", "letters", "alphabet", "numbers", "printed text", "handwritten text",
        "barcode", "qr code", "label", "price tag", "sticker", "seal"
    )

    # 11. ANIMALS, BIRDS, INSECTS & MARINE LIFE
    add(
        "dog", "puppy", "pet dog", "street dog", "guard dog", "cat", "kitten", "pet cat",
        "bird", "small bird", "pigeon", "dove", "sparrow", "crow", "raven", "eagle", "hawk",
        "falcon", "parrot", "green parrot", "macaw", "parakeet", "peacock", "peahen", "duck",
        "duckling", "swan", "goose", "owl", "woodpecker", "kingfisher", "seagull", "flamingo",
        "penguin", "pelican", "crane bird", "heron", "stork", "hummingbird", "canary", "robin",
        "chicken", "hen", "rooster", "chick", "turkey", "quail", "ostrich", "emu",
        "cow", "calf", "bull", "ox", "buffalo", "water buffalo", "goat", "baby goat", "sheep",
        "lamb", "ram", "horse", "mare", "foal", "pony", "donkey", "mule", "camel", "dromedary",
        "pig", "piglet", "boar", "rabbit", "bunny", "hare", "hamster", "guinea pig", "mouse",
        "rat", "squirrel", "chipmunk",
        "lion", "lioness", "lion cub", "tiger", "bengal tiger", "tiger cub", "cheetah", "leopard",
        "jaguar", "black panther", "cougar", "mountain lion", "elephant", "asian elephant",
        "african elephant", "baby elephant", "zebra", "giraffe", "baby giraffe", "rhinoceros",
        "rhino", "hippopotamus", "hippo", "bear", "brown bear", "grizzly bear", "black bear",
        "polar bear", "panda", "giant panda", "red panda", "wolf", "grey wolf", "fox", "red fox",
        "coyote", "jackal", "hyena", "wild dog", "monkey", "rhesus macaque", "langur", "baboon",
        "ape", "chimpanzee", "gorilla", "orangutan", "lemur", "kangaroo", "wallaby", "koala",
        "sloth", "anteater", "armadillo", "porcupine", "hedgehog", "skunk", "badger", "otter",
        "deer", "spotted deer", "stag", "doe", "fawn", "antelope", "gazelle", "elk", "moose",
        "reindeer", "llama", "alpaca", "yak",
        "snake", "cobra", "king cobra", "python", "viper", "rattlesnake", "anaconda",
        "lizard", "gecko", "house lizard", "chameleon", "iguana", "monitor lizard", "komodo dragon",
        "crocodile", "alligator", "caiman", "turtle", "sea turtle", "tortoise", "frog", "tree frog",
        "toad", "salamander",
        "fish", "goldfish", "clownfish", "betta fish", "guppy", "salmon", "tuna", "trout", "carp",
        "catfish", "shark", "great white shark", "hammerhead shark", "whale shark", "whale",
        "blue whale", "humpback whale", "killer whale", "orca", "dolphin", "porpoise", "seal",
        "sea lion", "walrus", "octopus", "squid", "giant squid", "cuttlefish", "jellyfish",
        "starfish", "sea star", "sea urchin", "crab", "hermit crab", "lobster", "shrimp", "prawn",
        "seahorse", "stingray", "manta ray", "eel", "moray eel",
        "butterfly", "monarch butterfly", "moth", "bee", "honeybee", "bumblebee", "wasp", "hornet",
        "ant", "ants", "fire ant", "black ant", "red ant", "beetle", "ladybug", "ladybird",
        "dragonfly", "damselfly", "grasshopper", "cricket", "locust", "cockroach", "fly", "housefly",
        "fruit fly", "mosquito", "spider", "tarantula", "jumping spider", "scorpion", "centipede",
        "millipede", "caterpillar", "earthworm", "snail", "garden snail", "slug", "termite", "tick"
    )

    # 12. PLANTS, TREES, NATURE & NATURAL ELEMENTS
    add(
        "tree", "banyan tree", "neem tree", "mango tree", "coconut tree", "palm tree", "pine tree",
        "oak tree", "peepal tree", "bamboo", "bamboo plant", "plant", "houseplant", "sapling",
        "saplings", "young plant", "bush", "shrub", "hedge", "green hedge",
        "flower", "rose", "red rose", "white rose", "pink rose", "lotus", "marigold", "sunflower",
        "jasmine", "hibiscus", "tulip", "orchid", "daisy", "lily", "carnation", "dahlia", "chrysanthemum",
        "grass", "green grass", "lawn", "moss", "fern", "succulent", "cactus", "aloe vera",
        "leaf", "green leaf", "dry leaf", "leaves", "tree branch", "branch", "twig", "tree trunk",
        "log", "wood log", "tree bark", "root", "tree root", "seed", "sprout",
        "fire", "flame", "bonfire", "campfire", "candle flame", "torch flame", "smoke", "plume of smoke",
        "ice", "ice cube", "ice block", "ice sheet", "icicle", "glacier", "snow", "snowdrift",
        "snowflake", "water", "water puddle", "puddle", "pond", "lake", "river", "stream", "creek",
        "waterfall", "fountain", "water fountain", "sea", "ocean", "wave", "ocean wave", "beach",
        "sand", "sand dune", "rock", "stone", "pebble", "boulder", "cliff", "mountain", "hill",
        "valley", "cave", "cloud", "white cloud", "dark cloud", "rain cloud", "clouds", "sun",
        "bright sun", "moon", "full moon", "crescent moon", "star", "stars", "sky", "blue sky",
        "rainbow", "lightning", "lightning bolt"
    )

    # 13. FOOD, FRUITS, VEGETABLES & DRINKS
    add(
        "food", "fruit", "vegetable", "meal", "snack",
        "apple", "red apple", "green apple", "banana", "ripe banana", "orange", "mandarin", "sweet lime",
        "mosambi", "grapes", "green grapes", "black grapes", "red grapes", "strawberry", "blueberry",
        "raspberry", "blackberry", "watermelon", "muskmelon", "cantaloupe", "honeydew melon",
        "pineapple", "papaya", "pomegranate", "guava", "lemon", "lime", "grapefruit", "peach",
        "plum", "apricot", "cherry", "pear", "kiwi", "avocado", "fig", "dates", "coconut", "green coconut",
        "custard apple", "dragon fruit", "lychee", "jackfruit", "mango", "alphonso mango",
        "tomato", "ripe tomato", "cherry tomato", "potato", "sweet potato", "onion", "red onion",
        "white onion", "spring onion", "garlic", "garlic clove", "ginger", "fresh ginger", "chilli",
        "green chilli", "red chilli", "capsicum", "green capsicum", "red capsicum", "yellow capsicum",
        "bell pepper", "carrot", "orange carrot", "red carrot", "radish", "white radish", "beetroot",
        "cucumber", "cabbage", "green cabbage", "purple cabbage", "cauliflower", "broccoli",
        "spinach", "palak", "lettuce", "coriander", "cilantro", "mint", "pudina", "curry leaves",
        "fenugreek", "methi", "peas", "green peas", "beans", "french beans", "string beans",
        "brinjal", "eggplant", "aubergine", "ladyfinger", "okra", "bhindi", "bitter gourd",
        "karela", "bottle gourd", "lauki", "ridge gourd", "turai", "snake gourd", "pumpkin",
        "corn", "sweet corn", "corn cob", "corn on the cob", "mushroom", "button mushroom",
        "rice", "steamed rice", "fried rice", "biryani", "chicken biryani", "veg biryani", "pulao",
        "roti", "chapati", "phulka", "naan", "butter naan", "garlic naan", "paratha", "aloo paratha",
        "puri", "poori", "bhatura", "bread", "white bread", "brown bread", "whole wheat bread",
        "toast", "garlic bread", "bun", "burger bun", "pav", "bagel", "croissant",
        "sandwich", "veg sandwich", "grilled sandwich", "club sandwich", "burger", "veg burger",
        "chicken burger", "cheeseburger", "pizza", "pizza slice", "cheese pizza", "margherita pizza",
        "pasta", "white sauce pasta", "red sauce pasta", "spaghetti", "macaroni", "noodles", "hakka noodles",
        "ramen", "soup", "tomato soup", "chicken soup", "vegetable soup", "salad", "green salad",
        "fruit salad", "curry", "paneer curry", "butter paneer", "chicken curry", "fish curry",
        "dal", "dal tadka", "dal makhani", "sambar", "rasam", "paneer", "tofu", "cheese", "cheese cube",
        "butter", "egg", "boiled egg", "fried egg", "half fry", "omelette",
        "samosa", "pakora", "vada", "medu vada", "batata vada", "dosa", "masala dosa", "plain dosa",
        "idli", "uttapam", "pav bhaji", "chole bhature", "momos", "steamed momos", "fried momos",
        "spring roll", "french fries", "potato chips", "chips", "crisps", "popcorn", "nachos",
        "cookie", "chocolate chip cookie", "biscuit", "cake", "birthday cake", "chocolate cake",
        "pastry", "cupcake", "muffin", "donut", "doughnut", "brownie", "ice cream", "ice cream cone",
        "ice cream cup", "ice cream scoop", "kulfi", "chocolate", "chocolate bar", "candy",
        "toffee", "lollipop", "chewing gum", "gulab jamun", "jalebi", "rasgulla", "kaju katli",
        "laddu", "barfi", "halwa",
        "water", "mineral water", "milk", "glass of milk", "milk packet", "curd", "yogurt", "lassi",
        "buttermilk", "chaas", "tea", "chai", "masala chai", "green tea", "black tea", "coffee",
        "filter coffee", "iced coffee", "cappuccino", "latte", "espresso", "juice", "orange juice",
        "apple juice", "mango juice", "lemonade", "nimbu pani", "coconut water", "soft drink",
        "soda", "cola", "cold drink", "energy drink", "smoothie", "milkshake", "chocolate shake"
    )

    # 14. PLAYGROUND, SPORTS, FITNESS, GAMES, TOYS & INSTRUMENTS
    add(
        "slide", "slides", "playground slide", "kids slide", "swing", "swings", "playground swing",
        "seesaw", "merry-go-round", "sandbox", "climbing frame", "jungle gym", "trampoline",
        "football", "soccer ball", "basketball", "volleyball", "cricket ball", "cricket bat",
        "cricket stumps", "cricket wicket", "cricket helmet", "batting pads", "batting gloves",
        "tennis ball", "tennis racket", "badminton racket", "shuttlecock", "table tennis racket",
        "ping pong paddle", "ping pong ball", "table tennis table", "baseball", "baseball bat",
        "baseball glove", "golf ball", "golf club", "golf bag", "rugby ball", "bowling ball",
        "bowling pin", "skate", "roller skates", "roller blades", "inline skates", "skateboard",
        "longboard", "surfboard", "snowboard", "skis", "ski poles", "boxing gloves", "punching bag",
        "dumbbell", "barbell", "kettlebell", "weight plate", "bench press", "treadmill",
        "exercise bike", "stationary bicycle", "elliptical trainer", "skipping rope", "jump rope",
        "resistance band", "gym mat",
        "guitar", "acoustic guitar", "electric guitar", "bass guitar", "classical guitar",
        "ukulele", "violin", "cello", "viola", "double bass", "piano", "grand piano", "upright piano",
        "keyboard", "electronic keyboard", "synthesizer", "drums", "drum kit", "snare drum",
        "bass drum", "cymbals", "drumsticks", "flute", "bamboo flute", "recorder", "saxophone",
        "trumpet", "trombone", "clarinet", "harmonica", "accordion", "harmonium", "tabla",
        "dholak", "dhol", "mridangam", "sitar", "veena", "tanpura", "sarod",
        "board game", "chess board", "chess set", "chess piece", "chess king", "chess queen",
        "ludo board", "carrom board", "carrom men", "carrom striker", "monopoly board",
        "playing cards", "card deck", "dice", "puzzle", "jigsaw puzzle", "rubiks cube",
        "toy", "toy car", "toy truck", "toy train", "toy airplane", "toy robot", "action figure",
        "doll", "barbie doll", "teddy bear", "stuffed toy", "stuffed animal", "plushie", "lego",
        "lego brick", "building blocks", "toy gun", "water gun", "kite", "balloon", "balloons",
        "party popper", "confetti"
    )
    # Load dynamically generated physical objects from WordNet
    wordnet_file = os.path.join(ROOT_DIR, "data", "wordnet_classes.txt")
    if os.path.exists(wordnet_file):
        with open(wordnet_file, "r", encoding="utf-8") as f:
            wn_words = [line.strip() for line in f if line.strip()]
        for w in wn_words:
            add(w)

    # Sort classes deterministically
    sorted_classes = sorted(list(classes))
    print(f"Total curated clean classes: {len(sorted_classes)}")
    return sorted_classes

def main():
    class_list = generate_class_list()
    txt_path = os.path.join(ROOT_DIR, "data", "world_classes.txt")
    cache_path = os.path.join(ROOT_DIR, "data", "world_classes_embeddings.pt")

    # 1. Write clean text file
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(class_list))
    print(f"Saved {len(class_list)} classes to {txt_path}")

    # 2. Compute YOLO-World CLIP embeddings
    model_path = os.path.join(ROOT_DIR, "yolov8s-world.pt")
    print(f"Loading {model_path} to compute text embeddings...")
    model = YOLO(model_path)
    
    print(f"Encoding {len(class_list)} classes with YOLO-World text encoder...")
    model.set_classes(class_list)
    
    txt_feats = model.model.txt_feats
    print(f"Computed txt_feats with shape: {txt_feats.shape}")
    
    # 3. Save precomputed embeddings cache
    torch.save({"txt_feats": txt_feats, "classes": class_list}, cache_path)
    print(f"Successfully saved precomputed embeddings cache to {cache_path}")

if __name__ == "__main__":
    main()
