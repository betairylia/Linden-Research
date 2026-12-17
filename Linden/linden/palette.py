"""ID ranges also define removable layers in the study viewer and .vox files."""

import numpy as np

ROOF = {
    "lagoon": "102437 13334a 14435b 155576 16698b 21839f 3c9cac 63b2bc 85c6cc",
    "oxblood": "351432 53213a 702242 922c42 b33c48 c9504d e36956 f28c68 f8a278",
    "iris": "191c37 292949 363362 414078 514f95 6263a5 7d7cc1 9795ce a9b9ed",
    "juniper": "132d33 153c42 165056 156364 1d7c76 359586 57aa91 7ac0a1 abdbc2",
    "fuchsia": "461331 7f1742 b21b4d d32353 ea305b f94b6e ff7b8d ffadb1 ffdddd",
    "irisblue": "211842 413073 523897 684ac6 7461e0 818af1 96bafb bce1ff e9fcff",
    "saffron": "531634 872138 b93537 dd502c f37033 ff9745 ffc46a ffe698 ffffda",
    "dawn": "392343 713a54 b96575 e9898b f6a397 ffbab1 ffd5bb ffe4ca fff8e2",
}
GROUPS = {
    11: "291a24 4c2730 7e4440 db8242 fbc96a 895227 c48334 f4b552 ffe29c",
    21: "8a6049 b88965 cfa275 e5ba87 eace99 f1d9ab f8e8c6 fff1d2 fff2de",
    31: "494251 635867 82747a a38e84 baa28e ceb396 e2caac ecd6b5 fff1dd",
    41: "271824 371f26 49272a 5a3130 743e31 904d32 ae653a c98249 e29f64",
    51: "512b2a 6a3830 884831 a35835 b86d3a cf8744 e69e53 f2b66c eec489",
    61: "362431 482633 643133 783d36 984835 b56038 bd793c d99453 f6c068",
    71: "102d36 153a42 19505a 19646b 257c78 3a9781 5fb294 9fc4a5 bdd0b4",
    81: "401d2b 6f2a37 963241 b94240 ce563d e47549 f2a761 fbd88b f5eb9f",
    91: "191722 232233 233449 335576 417797 5da3bb 8bd4de 94ede5 effff6",
    101: "512932 824029 9f4f27 c2772a eba238 ffc957 fff1ac 893c32 b84437",
    111: "432735 78293c ac3941 d65a44 ec7c53 f1ae68 f9cb83 fde4a0 f6f2dd",
    128: "ea7525 fc9b37 fdbb52 fedc7b fff2b2",
    140: "282336 343347 47485a 555b68 666e77 82847a 9a9985 b5ae95 cac4ac e9dab2",
    150: "153634 1b4c39 346540 598043 739744 92ae4e b2c760 cbd56a e1e777 f2f49b",
    160: "221a26 301e27 41262b 51302e 663f34 805039 976442 304735 456b3b 739443",
    170: "0a2a32 0f3f3b 135346 20694a 31804b 4e994b 72b34d 9ac856 c2da64 edef83",
    180: "432854 593576 7c499b a167bd c68cdb e0a5ed f3cef7 ffe4f5 fffff9 fdefac",
    190: "0b2b41 0b4156 0a5c74 097e91 1c99a7 3db3b6 6bcac4 9edde0 caf2eb ecffef",
    200: "57444a 756163 937972 b59480 ceae8c e0c199 f6d6a7 fae6bd fcf1d6 fffff2",
    220: "244c60 381e24 643938 8b4b2a b77443 f2b44d 99612b be7338 ffba4f f9d280",
    230: "414659 f0a13d 823c2a 402229 402229",
    235: "321f26 563127 89502b b4893f 0b3032 174839 296739 509139 86b640 b4ce55",
    245: "781733 a51d40 dc3555 f96977 ffb0a3 44225b 704098 9662ce c699f5 f1d2ff ffcd57",
    210: "501435 98274a b84152 d95760 ee7270 ff9380 ffb595 ffcbaa ffe3c4 fff6dc",
}

LAYERS = (
    "Skin",
    "Roofs",
    "Structure",
    "Openings",
    "Accents",
    "Stone",
    "Wood",
    "Foliage",
    "Water",
    "Path",
    "Car",
    "Counterweight",
    "Cables",
    "Climbers",
)
LUT = np.zeros(256, dtype=np.uint8)
LUT[1:21] = LUT[71:91] = 1
LUT[41:71] = 2
LUT[91:101] = LUT[128:133] = 3
LUT[101:128] = 4
LUT[140:160] = 5
LUT[160:170] = 6
LUT[170:190] = LUT[210:220] = 7
LUT[190:200] = 8
LUT[200:210] = 9
LUT[220:230] = 10
LUT[230:233] = 11
LUT[233:235] = 12
LUT[235:] = 13
LUT[0] = 255


def palette(theme):
    p = np.zeros((256, 4), np.uint8)
    colors = {1: ROOF[theme], **GROUPS}
    if theme in ("fuchsia", "irisblue", "saffron", "dawn"):
        colors[160] = "092d32 0b4141 12594d 136d4d 168950 38a254 65be5a 9fd760 155843 2d8060"
        colors[170] = "082f32 0b4142 075743 09774b 139958 29aa57 53bf61 8ed365 b8e271 fbed88"
        colors[71] = {
            "fuchsia": "672137 9c2148 c83258 e74865 ff6b7e ff999b ffc2a2 ffdeba fff1db",
            "irisblue": "342057 623677 813f97 a55fcd c782e4 d698eb e6bef8 f6e7ff fff7f5",
            "saffron": "761e32 ad2d38 d93e37 f16931 ff975a ffba73 ffd285 fff0ac fffcd9",
            "dawn": "4e2037 88304c b74163 e76c7d ff9c9f ffb7b4 ffd2bf fff4df fffff1",
        }[theme]
    for offset, s in colors.items():
        for i, color in enumerate(s.split(), offset):
            p[i] = (*bytes.fromhex(color), 255)
    return p
