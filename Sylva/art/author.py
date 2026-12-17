"""Draw the original Sylva kit. Running this module rewrites the three VOX files."""

from pathlib import Path

import numpy as np
from scipy import ndimage

from atelier import Kit

KIT = Path(__file__).with_name("kit")


def pigments(k):
    # Mulberry bark, jade, trailing wisteria, slate, fern, spring water
    k.colors(1, "291d32 41283a 593442 784747 995c4c bd815c")
    k.colors(7, "0c3542 105254 137062 239465 5cb966 a5d855")
    k.colors(13, "583273 8850b6 b776df e49bfa ffd2eb")
    k.colors(18, "2e2945 494362 675d77 89788b b19c9f ddcbba")
    k.colors(24, "265648 488743 86b638 cde45a")
    k.colors(28, "112f54 105281 148b9f 55cec6 bbffeb")
    # Heartwood, limestone, kingfisher, damask rose, twilight, grapevine
    k.colors(33, "341c2b 552c30 814038 ab603d d48b4d f1b964")
    k.colors(39, "82504b b87c5b d9a26d efc789 ffe0a9 fff1ce")
    k.colors(45, "10213b 113857 135978 127a89 20a69f 73d9b8")
    k.colors(51, "461637 771838 ae1e46 df3051 f8596a ff9486")
    k.colors(57, "151631 282457 413784 5953ad 8384d8 b1b4ff")
    k.colors(63, "103d3d 146453 2b955e 72c84d bee158")
    # Wrought iron, sealing wax, saffron, verdigris, linen
    k.colors(68, "1f1f35 41445d 697590 a7b6ce e8f4fb")
    k.colors(73, "65152c a0202f dc3330 f55c37 ff9a64")
    k.colors(78, "7c3421 ba5020 e87924 ffb231 ffdd79")
    k.colors(83, "09555c 068080 11b594 69ebbe c8fddd")
    k.colors(88, "a96750 c68455 e3b075 ffde99 fff5db")
    k.colors(103, "733828 b95d21 ec9828 ffc846 ffed93")
    k.colors(128, "ff6019 ff9525 ffd361 fff5a7 fffbda")
    # Distinct placeholder pigments visible when editing the cross sections.
    k.colors(200, "f2cd91 11838b ed445d 564ba1 31b48f 984d4a")


def drawing(text, inks, mirror=False):
    """Front elevation in reading order. Mirrored rows end on the centre column."""
    rows = [[inks[c] for c in line] for line in text.split()]
    a = np.array(rows[::-1], np.uint8).T
    if mirror:
        a = np.concatenate([a, a[-2::-1]], axis=0)
    return a


def arcade(k):
    # Inlaid timber posts, gilded keystone, lancet with two leaves of leaded glass.
    face = drawing(
        """
        abbaaaabba
        bccbbbbccb
        cggccccggc
        abbbeeebga
        bcdeffagga
        cddffabgoi
        cbdffagoii
        bcefaboiib
        bcefaoiiba
        bcefaibboo
        bcefabaaag
        bcefaoiiia
        bcefaijjja
        bcefaijjja
        bcefaijjja
        bcefaoiiia
        bcefaaoooa
        bcdabggggg
        bgaaabbbaa
        bcbccddccd
        bcaabbbabb
        abbbcccccc
        cddcccccdd
        abbaaaaaaa
    """,
        dict(a=33, b=34, c=35, d=37, e=42, f=44, g=105, o=129, i=130, j=131),
        mirror=True,
    )
    lining = face.copy()
    lining[lining == 44] = 43
    k.swatch("lancet", np.stack([face, lining, face], axis=1), 200)
    # Wall mapping holds column zero across the floor and ceiling.
    section = np.zeros((11, 24), np.uint8)
    for z, reach in enumerate([10, 10, 9, 8, 8, 9, 10] + [8] * 13 + [9, 10, 11, 10]):
        section[:reach, z] = 200
        section[: reach - 5, z] = 35 if z == 0 else 37
    k.profile("arcade", section, 7, fit="wall")


def textiles(k):
    # Offset the rows by half a shingle. The curved edge sits in deep shadow.
    for name, zone, base in [("plume", 201, 45), ("dusk", 203, 57)]:
        tile = np.empty((36, 1, 16), np.uint8)
        for x, z in np.ndindex(36, 16):
            row = z // 4
            u = x + 4 * (row % 2)
            edge = abs(u % 9 - 4)
            h = z % 4 - max(0, edge - 2)
            if h < 0:
                value = 1
            elif h == 0:
                value = 0
            else:
                value = 2 + ((u // 9 + row * 3) % 4 < 2)
            if name == "dusk" and row in (0, 2) and u // 9 == row and edge + abs(h - 2) <= 1:
                tile[x, 0, z] = 107 if edge == 0 else 105
            else:
                tile[x, 0, z] = base + value
        k.swatch(name, tile, zone)

    # Petals fold along a shaded vein and fade to pale pink at the rim.
    silk = drawing(
        """
        abbbbbbbccc
        abbbbbbcccc
        abbbbbccccc
        abbbbcccccc
        abbbccccccd
        abbbccccddd
        abbccccdddd
        abcccccdddd
        abccccddddd
        abcccddddde
        abccdddeddd
        abcdddddddd
        abccdddeddd
        abccdddddde
        abcccdddddd
        abccccddddd
    """,
        dict(a=52, b=53, c=54, d=55, e=56),
        mirror=True,
    )
    k.swatch("silk", silk[:, None, :], 202)

    # Stained-glass leaf with a diamond pearl. The top half collapses into the bud.
    jade = drawing(
        """
        aabbbbcccccc
        aabbbbcccccc
        aabbbccccccc
        aabbbcccccdd
        aabbccccddcc
        aabbccddcccb
        abbccdcccbba
        abcddccbbbaa
        abcddcbbbaaa
        abcddcbbbaag
        abcddcbbbaag
        abcddcbbbagG
        abcddcbbbaag
        abccddcbbaaa
        abbccddcbbaa
        aabbccddccbb
        aaabbcccddcc
        gaaabbccccdd
        ggaaabbccccc
        Gggaaabbbccc
        ggaaabbccccc
        gaaabbccccdd
        aaabbcccddcc
        aabbccddccbb
    """,
        dict(a=45, b=83, c=84, d=85, g=105, G=107),
        mirror=True,
    )
    k.swatch("jade", jade[:, None, :], 204)

    ribs = drawing(
        """
        gbbccdcbba
        cbbccdcbba
        cbbccdcbba
        gbbcccccba
        cbbccdcbba
        cbbccdcbba
    """,
        dict(a=33, b=34, c=35, d=36, g=105),
        mirror=True,
    )
    k.swatch("cask", ribs[:, None, :], 205)


def silhouette(k, name, *layers):
    """Read radii from the wall seat upward, grouping consecutive rows by pigment."""
    rows = [(radius, ink) for ink, radii in layers for radius in radii]
    a = np.zeros((max(r for r, _ in rows), len(rows)), np.uint8)
    for z, (r, ink) in enumerate(rows):
        a[:r, z] = ink
    k.profile(name, a, 23)


def millinery(k):
    silhouette(
        k,
        "bell",
        (33, [25]),
        (104, [27]),
        (106, [29]),
        (45, [29, 28]),
        (201, [26, 24, 22, 21, 21, 19, 18, 17, 17, 16, 15, 14, 14, 13, 13, 12, 12, 11, 11, 10, 10, 9]),
        (45, [9]),
        (105, [10]),
        (107, [10]),
        (46, [9]),
        (201, [10, 10, 9, 9, 8, 7, 6, 5]),
        (104, [4]),
        (106, [4, 3]),
    )
    silhouette(
        k,
        "petal",
        (34, [25]),
        (106, [28]),
        (56, [29, 29]),
        (55, [28, 27]),
        (202, [26, 25, 24, 23, 22, 21, 20, 18]),
        (51, [17]),
        (56, [21, 22]),
        (55, [21]),
        (202, [20, 19, 18, 17, 15, 14, 12]),
        (51, [11]),
        (64, [10, 10]),
        (65, [9, 7]),
        (105, [6]),
        (106, [5, 4]),
    )
    silhouette(
        k,
        "spire",
        (33, [25]),
        (103, [27]),
        (106, [29]),
        (57, [28]),
        (203, [26, 24, 22, 21, 20, 19, 18, 17, 17, 16, 15, 14, 13, 12]),
        (57, [12]),
        (106, [15]),
        (58, [14]),
        (203, [13, 12, 12, 11, 10, 10, 9, 9, 8, 8, 7, 7, 6, 6]),
        (57, [6]),
        (105, [7]),
        (60, [6, 6, 5, 5, 4, 4]),
        (104, [3]),
        (106, [3, 3, 2, 2]),
    )
    silhouette(
        k,
        "hood",
        (34, [25]),
        (41, [27]),
        (43, [28]),
        (104, [29]),
        (106, [29]),
        (83, [29]),
        (204, [29, 29, 28, 28, 28, 27, 27, 26, 25, 24, 23, 22, 20, 18, 16, 13, 10]),
        (83, [9]),
        (105, [8]),
        (106, [7]),
        (84, [6, 5]),
        (105, [4]),
    )
    silhouette(
        k,
        "keel",
        (36, [26]),
        (105, [26]),
        (33, [25]),
        (205, [24, 24, 23, 22, 21]),
        (104, [21]),
        (106, [20]),
        (205, [18, 16, 13, 10]),
        (33, [8]),
        (105, [7, 6]),
        (33, [5, 4]),
        (106, [3]),
    )


def blank(w, d, h):
    return np.zeros((w, d, h), np.uint8)


def pedestal(a, x, y, colours):
    """Stack bevelled squares at (x, y), starting at floor height."""
    for z, (r, ink) in enumerate(colours):
        a[x - r : x + r + 1, y - r : y + r + 1, z] = ink
        if r > 1:
            for i in (x - r, x + r):
                for j in (y - r, y + r):
                    a[i, j, z] = 0


def workshop(k):
    # Hearth with recessed firebox. Build staggered courses of fired bricks.
    a = blank(11, 9, 13)
    a[1:10, :, :3] = 69
    a[:, 1:, 0] = 70
    a[:, :8, 2] = 68
    a[1:10, :7, 3] = 69
    a[2:9, 1:7, 3] = 73
    a[3:8, 2:7, 3] = 128
    for z in range(4, 10):
        a[1:10, 4:, z] = 34
        for x in range(1, 10):
            a[x, 3:, z] = [35, 39, 36][((x + (z % 2) * 2) // 3 + z) % 3]
        if z < 9:
            w = 3 if z < 8 else 2
            a[5 - w : 6 + w, 3:7, z] = 0
            a[5 - w : 6 + w, 7, z] = 68
    for x, h in enumerate([2, 4, 3, 5, 3, 2, 1], 2):
        a[x, 5:7, 4 : 4 + h] = 128
        a[x, 4, 4 : 3 + h] = 129
        a[x, 3, 4 : 2 + h] = 131
    a[:, 2:, 9] = 69
    a[1:10, 3:, 10] = 70
    a[3:8, 4:, 11] = 69
    a[2:9, 3:, 12] = 68
    a[4:7, 2, 9] = 104
    a[5, 2, 9:11] = 106
    a[[1, 9], 2, 2:4] = 105
    k.piece("forge", a)

    a = blank(11, 5, 9)
    pedestal(a, 5, 2, [(2, 34), (2, 69), (2, 36), (2, 37), (2, 68)])
    a[2:9, 0:5, 4] = 69
    a[4:7, 1:4, 5] = 68
    a[3:9, 1:4, 6] = 69
    a[1:10, 1:4, 7] = 70
    a[3:11, :, 7] = 69
    a[3:11, :, 8] = 71
    a[:3, 2, 8] = 71
    a[1:3, 1:4, 8] = 70
    a[5, 0, 7] = 105
    k.piece("anvil", a)

    # Ribbed leather and two long handles, with a bronze nozzle pointing left.
    a = blank(11, 7, 9)
    for z, ink in enumerate([34, 37, 73, 75, 73, 75, 73, 35, 37]):
        w = 3 if z in (0, 1, 3, 5, 7, 8) else 2
        a[4:8, 3 - w : 4 + w, z] = ink
        a[3:9, 4 - w : 3 + w, z] = ink
        a[2, 2:5, z] = 104
    a[0:2, 3, 4] = 106
    a[1:3, 2:5, 3:6] = 105
    for z in (1, 7):
        a[8:, 3, z] = 36
        a[9, 3, z] = 105
    a[5:7, :, 8] = 103
    a[5:7, ::3, 8] = 106
    k.piece("bellows", a)


def bench():
    a = blank(11, 7, 9)
    for x in (1, 9):
        for y in (1, 5):
            a[x, y, :5] = [34, 105, 35, 36, 34]
    a[1:10, 1:6, 4] = 35
    a[:, :, 5] = 37
    a[:, 1::2, 5] = 38
    a[[1, 9], :, 5] = 36
    return a


def inn(k):
    # Velvet quilt with saffron edging, a bolster and turned cherry posts.
    a = blank(11, 7, 9)
    a[:, :, 2] = 34
    a[:, :, 3] = 37
    a[1:10, :, 4] = 43
    a[4:10, :, 4:6] = 53
    a[5:10, 1:6, 5] = 54
    a[4, :, 5] = 106
    a[6:9, 3, 5] = 55
    a[7, 2:5, 5] = 55
    a[7, 3, 5] = 107
    a[1:3, 1:6, 5] = 44
    a[0, :, 4:7] = 35
    a[0, 2:5, 7] = 37
    a[0, 3, 8] = 105
    for x, h in [(0, 9), (10, 7)]:
        for y in (0, 6):
            a[x, y, :h] = 35
            a[x, y, 1] = 37
            a[x, y, h - 1] = 106
    k.piece("bed", a)

    a = bench()
    a[4:7, :, 5] = 84
    a[5, :, 5] = 86
    a[3:8, 2:5, 6] = 92
    a[4:7, 1:6, 6] = 92
    a[4:7, 2:5, 7] = 80
    a[5, 2:5, 8] = [81, 82, 81]
    a[1, 3, 6:9] = [83, 85, 44]
    a[9, 2, 6:9] = [83, 85, 44]
    k.piece("table", a)

    a = blank(9, 7, 13)
    pedestal(a, 4, 3, [(3, 68), (2, 69), (3, 70), (3, 58), (3, 59), (3, 59), (3, 104), (3, 68), (3, 70)])
    a[2:7, 0, 2:7] = 68
    a[3:6, 0, 3:6] = 128
    a[4, 0, 3:6] = 105
    a[3:6, 4:, 9:13] = 69
    a[3:6, 4:, 11] = 105
    a[3:6, 0:3, 9:11] = 84
    a[3:6, 0:3, 11] = 85
    a[4, 1, 12] = 106
    a[2, 1, 10:12] = 105
    a[6:8, 1, 10] = 85
    a[7, 1, 11] = 106
    k.piece("stove", a)


def stationery(k):
    a = bench()
    a[2:9, 1:6, :5] = 36
    a[2:9, 1, 0] = 34
    a[2:9, 1, 3] = 37
    a[4:7, 0, 2:5] = 84
    a[5, 0, 2:5] = [105, 107, 105]
    a[2:5, 2:5, 6] = 91
    a[3, 3:5, 6] = 35
    a[8, 2, 6:9] = [104, 106, 107]
    a[7:10, 2, 6] = 105
    k.piece("counter", a)

    a = bench()
    a[3:7, 1:5, 6] = 92
    a[4:6, 2, 6] = 89
    a[8:10, 3:5, 6] = 57
    a[8, 3, 7:9] = 60
    a[9, 3, 8] = 62
    a[1:3, 3:6, 6:9] = 34
    a[1:3, 3:6, 7] = 91
    a[1:3, 3:6, 8] = 75
    a[1:10, 1:6, 1] = 35
    k.piece("desk", a)

    # Cubbyholes and a pile of tied letters.
    a = blank(11, 5, 13)
    a[:, 4, :] = 33
    a[::5, :, :] = 35
    a[:, :, ::4] = 36
    a[:, 0, ::4] = 37
    for x, z, h in [(1, 1, 3), (7, 1, 1), (6, 5, 2), (1, 9, 2), (6, 9, 3)]:
        a[x : x + 3, 1:4, z : z + h] = 92
        a[x + 1, 1:4, z : z + h] = 75
    a[::5, 0, ::4] = 105
    k.piece("mail", a)

    a = blank(11, 7, 9)
    for x, y, h in [(3, 3, 9), (8, 2, 7)]:
        for z in range(h):
            r = 1 if z >= h - 3 or z == 0 else 2
            a[x - r : x + r + 1, y - r : y + r + 1, z] = 90
            if r == 2:
                a[x - 2 : x + 3 : 4, y - 2 : y + 3 : 4, z] = 0
            if z == h - 2:
                a[x - 1 : x + 2, y - 1 : y + 2, z] = 75
        a[x, y - 2, 2:4] = [75, 92]
    k.piece("sacks", a)


def sundries(k):
    a = blank(7, 7, 9)
    pedestal(a, 3, 3, [(2, 34), (2, 36), (3, 69), (3, 36), (3, 37), (3, 36), (3, 69), (2, 36), (2, 35)])
    a[2:5, 2:5, 8] = 37
    a[4, 4, 8] = 105
    k.piece("barrel", a)

    a = blank(9, 7, 7)
    a[:, :, :5] = 35
    a[:, :, 1:4] = 37
    a[:, 1:6, 5] = 36
    a[:, 2:5, 6] = 37
    for x in (1, 7):
        a[x][a[x] > 0] = 69
        a[x, 0, [0, 4]] = 105
    a[3:6, 0, 3:5] = 106
    a[4, 0, 3] = 68
    k.piece("chest", a)

    a = blank(9, 7, 9)
    pedestal(a, 4, 3, [(1, 83), (2, 84), (2, 85), (2, 84), (2, 105)])
    a[2:7, 2:5, 5] = 64
    a[1:8, 3, 5] = 66
    for x, y, z, c in [(2, 3, 6, 55), (4, 4, 8, 16), (6, 2, 7, 56)]:
        a[x, y, 5:z] = 65
        a[x - 1 : x + 2, y, z] = c
        a[x, y - 1 : y + 2, z] = c
        a[x, y, z] = 107
    k.piece("flowers", a)

    a = blank(5, 5, 9)
    pedestal(
        a, 2, 2, [(0, 105), (1, 104), (1, 129), (1, 131), (1, 131), (1, 130), (2, 106), (1, 46), (0, 105)]
    )
    a[1:4:2, 1:4:2, 2:6] = 104
    k.piece("lantern", a)

    frame = drawing(
        """
        .....g
        ....bg
        ...bgb
        ..bgbo
        .bgbii
        .gbjia
        .bjaaa
        .bjija
        .bjija
        .bjija
        .boioa
        bgcccc
        .bbaaa
    """,
        {".": 0, "a": 33, "b": 35, "c": 37, "g": 106, "o": 129, "i": 130, "j": 131},
        mirror=True,
    )
    a = blank(11, 5, 13)
    a[:, 2:, :] = frame[:, None, :]
    a[:, 1, :] = np.where(frame < 128, frame, 0)
    a[:, 0, 1] = 37
    a[::5, 0, 1] = 106
    k.piece("window", a)


def finials(k):
    # All signs perch on a turned brass socket and read from both sides.
    def casting(name, design, inks, depth=3):
        face = drawing(design, inks | {".": 0})
        w, h = face.shape
        a = blank(w, 7, h + 4)
        pedestal(a, w // 2, 3, [(3, 103), (2, 105), (1, 106), (1, 105)])
        edge = (7 - depth) // 2
        a[:, edge : 7 - edge, 4:] = face[:, None, :]
        k.piece(name, a)

    casting(
        "smith",
        """
        ......r......
        .....rr..r...
        ....rro..r...
        ...rroorror..
        ...rooiooor..
        ....oiiior...
        ggggggggggggg
        .bbaaaaaaaaaa
        ...bbbbbbbbbb
        .....ccccbb..
        ......cccc...
        .....bcacb...
        ....ggggggg..
    """,
        dict(r=75, o=128, i=130, g=106, a=71, b=69, c=68),
        depth=5,
    )

    casting(
        "inn",
        """
        ....ggggg....
        ..ggggg......
        .gggi........
        .ggi.......i.
        gggi......iii
        gggi.......i.
        gggi.........
        ggggi.......g
        .ggggi.....gg
        .agggggggggga
        ..agggggggga.
        ....aaaaaa...
    """,
        dict(g=106, a=104, i=131),
    )
    # Thin gold wire suspends the little star from the moon's horn.
    k.pieces["inn"][8:12, 3, 15] = 105
    k.pieces["inn"][11, 3, 13:16] = 105

    casting(
        "post",
        """
        i...........i
        ii.........ii
        gii.......iig
        .gii.....iig.
        igggggggggggi
        .grwwwwwwwrg.
        igwrwwwwwrwgi
        .gwwrwwwrwwg.
        .gwwwrrrwwwg.
        .gwwrororwwg.
        .gwrwwrwwrwg.
        .grwwwwwwwrg.
        .ggggggggggg.
    """,
        dict(i=131, g=105, r=75, o=77, w=92),
    )
    for y in (1, 5):
        k.pieces["post"][5:8, y, 7:10] = 75
        k.pieces["post"][6, y, 8] = 106


def original():
    kit = Kit()
    for draw in (pigments, arcade, textiles, millinery, workshop, inn, stationery, sundries, finials):
        draw(kit)
    return kit


def check(kit):
    for name, piece in kit.pieces.items():
        n = ndimage.label(piece != 0)[1]
        assert n == 1 and piece[:, :, 0].any(), (name, n)
    for name, profile in kit.profiles.items():
        assert ndimage.label(profile.image != 0)[1] == 1, name


if __name__ == "__main__":
    original_kit = original()
    check(original_kit)
    original_kit.save(KIT)
    imported = Kit.load(KIT)
    check(imported)
    np.testing.assert_array_equal(original_kit.palette, imported.palette)
    for a, b in zip(original_kit.models(), imported.models(), strict=True):
        assert a[:2] == b[:2]
        np.testing.assert_array_equal(a[2], b[2])
    print(
        f"Verified {len(imported.profiles)} profiles, {len(imported.swatches)} "
        f"swatches and {len(imported.pieces)} pieces in {KIT}"
    )
