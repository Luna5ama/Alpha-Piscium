"""Build four original, deterministic 1.21.11 scenes for Vibris. Requires numpy and nbtlib.

Run with a NEW output directory. Copy its AP6-Foundry directory to the test
instance's saves and merge its presets into config/vibris/presets.json.
No existing world, player data or resource pack is used.
"""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import struct
import zlib

import nbtlib as nbt
import numpy as np

WORLD = "AP6-Foundry"
SEED = 509021111206
VERSION = 4671
SHOTS = {
    # All poses are player feet in the overworld. Positive Z is forward at yaw 0.
    "garden": (1.5, 65.2, -8.5, -3.0, 10.0, 3000),
    "nave": (96.5, 66.0, -7.5, 0.0, -5.5, 3350),
    "market": (-96.5, 64.7, -6.5, 3.0, 5.0, 18000),
    "gallery": (0.5, 64.6, -104.5, -11.0, 15.0, 4800),
    "home": (0.5, 67.0, -12.5, 0.0, 13.0, 4500),
    "arched": (90.5, 66.0, 17.5, -18.0, -6.0, 3700),
    "pond": (-5.5, 64.1, -102.5, -22.0, 15.0, 9200),
}


def catalog():
    rows = []
    for scene, (x, y, z, yaw, pitch, tick) in SHOTS.items():
        for h in (720, 1080):
            rows.append(dict(
                id=f"ap6-{scene}-{h}p", save_id="ap6-foundry", save_name=WORLD,
                dimension_id="minecraft:overworld", position=[x, y, z], yaw=yaw,
                pitch=pitch, fov=70.0, tick=tick, weather="clear",
                resolution=[h * 16 // 9, h], settings_preset_id="default",
                tags=["ap6", scene],
            ))
    return dict(schema_version=2, presets=rows)


class District:
    """Inclusive boxes relative to a floor at y=63 and a district's centre line."""

    def __init__(self, world, x, z):
        self.world = world
        self.x = x
        self.z = z

    def box(self, block, x, y, z, x2=None, y2=None, z2=None):
        x1, x2 = sorted((x, x if x2 is None else x2))
        y1, y2 = sorted((y, y if y2 is None else y2))
        z1, z2 = sorted((z, z if z2 is None else z2))
        assert -3 <= y1 <= y2 < 65
        assert -144 <= self.x + x1 <= self.x + x2 < 144
        assert -144 <= self.z + z1 <= self.z + z2 < 176
        block_id = self.world.states.setdefault(block, len(self.world.states))
        self.world.blocks[3 + y1:4 + y2, 144 + self.z + z1:145 + self.z + z2,
                          144 + self.x + x1:145 + self.x + x2] = block_id


def garden(d):
    b = d.box
    b("moss_block", -38, 0, -24, 38, 0, 75)
    b("stone_bricks", -4, 0, -24, 4, 0, 73)
    b("andesite", -2, 0, -23, 2, 0, 73)
    for z in range(-22, 74, 3):
        b("polished_andesite", -2, 0, z, 2, 0, z)
    for side, facing in [(-1, "west"), (1, "east")]:
        for x in range(4, 36, 6):
            b("cobblestone", x * side, 0, -20, x * side, 0, 69)
            rail = "spruce_fence[north=true,south=true]"
            b(rail, x * side, 1, -20, x * side, 1, 69)
            for z in range(-18 + x % 3, 69, 6):
                b("stripped_spruce_log", x * side, 1, z, x * side, 2, z)
                b("lantern", x * side, 3, z)
                b("oak_fence[east=true,west=true]", (x+1)*side, 1, z, (x+5)*side, 1, z)
                for i in range(3):
                    b(f"stone_brick_stairs[facing={facing}]", (x+1+i)*side, 1+i, z+1,
                      (x+1+i)*side, 1+i, z+4)
                b("azalea_leaves[persistent=true]", (x+4)*side, 2, z+1, (x+5)*side, 3, z+4)
        for x in (8, 17, 25, 34):
            for z in range(-16 + x % 7, 68, 8):
                h = 6 + (x+z) % 4
                for y, r in [(h-2, 3), (h-1, 4), (h, 3), (h+1, 2)]:
                    for offset in range(-r, r+1):
                        width = min(r, r+1-abs(offset)//2)
                        leaf = "oak_leaves" if (x+z) % 3 else "birch_leaves"
                        b(leaf+"[persistent=true]", x*side-width, y, z+offset,
                          x*side+width, y, z+offset)
                b("oak_log", x*side, 1, z, x*side, h, z)
        for z in range(6, 70, 12):
            b("stone_bricks", 3*side, 1, z, 3*side, 4, z)
            b("dark_oak_log[axis=x]", -4, 5, z, 4, 5, z)
            b("spruce_stairs[facing=north]", -4, 6, z, 4, 6, z)
            b("flowering_azalea_leaves[persistent=true]", -3, 7, z, 3, 7, z)
            b("lantern[hanging=true]", side*2, 4, z)


def nave(d):
    b = d.box
    b("polished_diorite", -24, 0, -20, 24, 0, 148)
    b("red_terracotta", -3, 0, -16, 3, 0, 141)
    for side in (-1, 1):
        b("yellow_terracotta", 4*side, 0, -15, 4*side, 0, 141)
        b("stone_bricks", 22*side, 1, -20, 22*side, 29, 148)
        for x in range(23):
            h = 42 - x if x < 13 else 30
            b("dark_prismarine", x*side, h, -20, x*side, h, 148)
        for z in range(-16, 145, 10):
            b("tuff_bricks", 10*side, 1, z-1, 12*side, 32, z+1)
            b("quartz_pillar", 9*side, 1, z, 9*side, 25, z)
            b("chiseled_quartz_block", 8*side, 1, z, 8*side, 2, z)
            b("polished_deepslate", 8*side, 24, z-1, 13*side, 25, z+1)
            for i in range(9):
                b("smooth_quartz", i*side, 39-i, z, i*side, 41-i, z)
                b("chiseled_stone_bricks", i*side, 39-i, z)
            for i in range(5):
                for sign in (-1, 1):
                    b("stone_bricks", 10*side, 17+i*2, z+i*sign, 12*side, 30, z+i*sign)
            for offset in range(2, 9):
                pane = ["orange_stained_glass", "cyan_stained_glass", "glass"][offset % 3]
                b(pane, 22*side, 4, z+offset, 22*side, 26-abs(offset-5), z+offset)
            for offset in (2, 5, 8):
                b("polished_diorite", 21*side, 1, z+offset, 21*side, 27, z+offset)
            for offset in (2, 5, 8):
                b("dark_oak_stairs[facing=south]", 5*side, 1, z+offset, 8*side, 1, z+offset)
            b("gold_block", 8*side, 6, z)
            b("ochre_froglight", 8*side, 7, z)
            b("polished_andesite", -21, 0, z, 21, 0, z)
    for z in range(3, 145, 20):
        b("iron_chain", 0, 15, z, 0, 42, z)
        for i in range(-3, 4):
            for j in range(-3, 4):
                if 6 <= i*i+j*j <= 11:
                    b("gold_block", i, 14, z+j)
                    if (i+j) % 2:
                        b("lantern[hanging=true]", i, 13, z+j)
        b("gold_block", -3, 14, z, 3, 14, z)
        b("gold_block", 0, 14, z-3, 0, 14, z+3)
    for z in (-20, 148):
        b("stone_bricks", -22, 1, z, 22, 42, z)
        for x in range(-10, 11):
            b("yellow_stained_glass", x, 8, z, x, 32-abs(x), z)
            if x % 4 == 0:
                b("smooth_quartz", x, 3, z, x, 32-abs(x), z)


def market(d):
    b = d.box
    b("deepslate_tiles", -36, 0, -25, 36, 0, 88)
    for z in range(-22, 85, 3):
        b("polished_deepslate", -6, 0, z, 6, 0, z)
    lights = ["shroomlight", "sea_lantern", "ochre_froglight", "pearlescent_froglight"]
    for side in (-1, 1):
        for i, z in enumerate(range(-19, 82, 7)):
            color = ["red", "cyan", "orange", "blue"][(i + side) % 4]
            light = lights[(i + side + 1) % 4]
            b("bricks", 12*side, 1, z, 26*side, 11+i%4*3, z+6)
            b("dark_oak_planks", 11*side, 1, z, 11*side, 10, z+6)
            for h in (3, 7, 10):
                b(light, 11*side, h, z+2, 11*side, h, z+4)
                b(color+"_stained_glass", 10*side, h, z+2, 10*side, h, z+4)
            for j in range(6):
                b("white_wool" if j%2 else color+"_wool", 4*side, 5, z+j, 9*side, 5, z+j)
                b("spruce_stairs[facing=north]", 5*side, 1, z+j)
            for k in (0, 5):
                b("stripped_mangrove_log", 5*side, 1, z+k, 5*side, 5, z+k)
                b("lantern[hanging=true]", 4*side, 4, z+k)
            b(light, 6*side, 2, z+2, 6*side, 3, z+3)
            b("dark_oak_fence[north=true,south=true]", 4*side, 1, z+1, 4*side, 1, z+4)
            b("iron_chain[axis=x]", -11, 8, z, 11, 8, z)
            for x in (-6, -3, 0, 3, 6):
                b(lights[(x+i)%4], x, 7, z)
                b("lantern[hanging=true]", x, 6, z)
    b("polished_blackstone_bricks", -17, 1, 86, 17, 19, 86)


def gallery(d):
    b = d.box
    b("iron_block", -17, 0, -17, 17, 0, 28)
    b("polished_blackstone", -17, 13, -17, 17, 13, 28)
    for z in (-17, 28):
        b("dark_prismarine", -17, 1, z, 17, 12, z)
        b("packed_ice", -12, 2, z, 12, 10, z)
        for x in range(-12, 13, 4):
            b("sea_lantern", x, 1, z, x, 11, z)
    for side in (-1, 1):
        b("deepslate_tiles", side*17, 1, -17, side*17, 12, 28)
        b("blue_ice", side*16, 1, -16, side*16, 11, 27)
        b("glass", side*15, 2, -16, side*15, 10, 27)
        b("gold_block", side*4, 0, -16, side*4, 0, 27)
        b("dark_prismarine", side*5, -1, -14, side*13, -1, 25)
        b("water[level=0]", side*5, 0, -14, side*13, 0, 25)
        for i, z in enumerate(range(-14, 26, 5)):
            b("quartz_pillar", side*14, 1, z, side*14, 12, z)
            b("ochre_froglight", side*13, 2, z, side*13, 10, z)
            b("gold_block", side*11, 11, z, side*15, 12, z)
            b("iron_chain", side*6, 6, z, side*6, 12, z)
            b("shroomlight" if i%2 else "sea_lantern", side*6, 5, z)
            b("gold_block", side*6, 4, z)
            b("quartz_bricks", side*4, 1, z, side*4, 1, z)
            b("lantern", side*4, 2, z)
            b("pearlescent_froglight", -11, 13, z, 11, 13, z)
    b("blue_ice", -3, 0, -15, 3, 0, 27)
    b("black_concrete", -3, 0, -8, 3, 0, 8)
    b("glass", -3, 1, -8, 3, 1, 8)
    b("black_stained_glass", -5, 1, 15, 5, 9, 15)
    b("gold_block", -5, 10, 15, 5, 10, 15)
    for x in (-6, 6):
        b("gold_block", x, 1, 15, x, 10, 15)


def state(spec):
    name, _, props = spec.partition("[")
    result = nbt.Compound(Name=nbt.String("minecraft:" + name))
    if props:
        result["Properties"] = nbt.Compound({
            k: nbt.String(v) for k, v in (p.split("=") for p in props[:-1].split(","))
        })
    return result


def block_states(ids, palette):
    unique, index = np.unique(ids.ravel(), return_inverse=True)
    result = nbt.Compound(palette=nbt.List[nbt.Compound]([palette[i] for i in unique]))
    if len(unique) > 1:
        bits = max(4, (len(unique)-1).bit_length())
        count = 64 // bits
        padded = np.pad(index.astype(np.uint64), (0, -len(index) % count))
        shifts = np.arange(count, dtype=np.uint64) * bits
        packed = np.bitwise_or.reduce(padded.reshape(-1, count) << shifts, axis=1)
        result["data"] = nbt.LongArray(packed.view(np.int64))
    return result


def make_level():
    layers = [("bedrock", 1), ("stone", 123), ("dirt", 3), ("grass_block", 1)]
    settings = nbt.Compound(
        biome=nbt.String("minecraft:plains"), features=nbt.Byte(0), lakes=nbt.Byte(0),
        structure_overrides=nbt.List[nbt.String](),
        layers=nbt.List[nbt.Compound]([
            nbt.Compound(block=nbt.String("minecraft:"+name), height=nbt.Int(height))
            for name, height in layers
        ]),
    )
    overworld = nbt.Compound(type=nbt.String("minecraft:overworld"), generator=nbt.Compound(
        type=nbt.String("minecraft:flat"), settings=settings))
    dims = nbt.Compound({"minecraft:overworld": overworld})
    for dim, preset in [("the_end", "end"), ("the_nether", "nether")]:
        biome = nbt.Compound(type=nbt.String("minecraft:the_end")) if preset == "end" else nbt.Compound(
            type=nbt.String("minecraft:multi_noise"), preset=nbt.String("minecraft:nether"))
        dims["minecraft:"+dim] = nbt.Compound(type=nbt.String("minecraft:"+dim),
            generator=nbt.Compound(type=nbt.String("minecraft:noise"),
                                   settings=nbt.String("minecraft:"+preset), biome_source=biome))
    return nbt.File({"Data": nbt.Compound(
        DataVersion=nbt.Int(VERSION), version=nbt.Int(19133), LevelName=nbt.String(WORLD),
        Version=nbt.Compound(Name=nbt.String("1.21.11"), Id=nbt.Int(VERSION),
                             Snapshot=nbt.Byte(0), Series=nbt.String("main")),
        DragonFight=nbt.Compound(NeedsStateScanning=nbt.Byte(1), DragonKilled=nbt.Byte(0),
                                 PreviouslyKilled=nbt.Byte(0)),
        WorldGenSettings=nbt.Compound(seed=nbt.Long(SEED), generate_features=nbt.Byte(0),
                                     bonus_chest=nbt.Byte(0), dimensions=dims),
        DataPacks=nbt.Compound(Enabled=nbt.List[nbt.String](["vanilla"]), Disabled=nbt.List[nbt.String]()),
        GameType=nbt.Int(1), allowCommands=nbt.Byte(1), hardcore=nbt.Byte(0), initialized=nbt.Byte(1),
        Difficulty=nbt.Byte(0), Time=nbt.Long(3000), DayTime=nbt.Long(3000),
        clearWeatherTime=nbt.Int(1000000), raining=nbt.Byte(0), thundering=nbt.Byte(0),
        spawn=nbt.Compound(dimension=nbt.String("minecraft:overworld"), pos=nbt.IntArray([0, 65, -12]),
                           yaw=nbt.Float(0), pitch=nbt.Float(0)),
        game_rules=nbt.Compound({
            "minecraft:advance_time": nbt.Byte(0), "minecraft:advance_weather": nbt.Byte(0),
            "minecraft:spawn_mobs": nbt.Byte(0), "minecraft:random_tick_speed": nbt.Int(0),
            "minecraft:respawn_radius": nbt.Int(0),
        }),
    )})


class World:
    def __init__(self):
        self.states = dict(air=0, bedrock=1, stone=2, dirt=3, grass_block=4)
        self.blocks = np.zeros((68, 320, 288), dtype=np.uint16)
        self.blocks[:3] = 3
        self.blocks[3] = 4
        garden(District(self, 0, 0))
        nave(District(self, 96, 0))
        market(District(self, -96, 0))
        gallery(District(self, 0, -96))
        self.palette = [state(s) for s in self.states]

    def chunk(self, cx, cz, blocks):
        sections = nbt.List[nbt.Compound]()
        for y in range(-4, 8):
            if y < 4:
                ids = np.full((16, 16, 16), 2, dtype=np.uint16)
                if y == -4:
                    ids[0] = 1
                if y == 3:
                    ids[-4:] = blocks[:4]
            else:
                base = y*16 - 60
                ids = blocks[base:base+16]
                if not ids.any():
                    continue
            sections.append(nbt.Compound(
                Y=nbt.Byte(y), block_states=block_states(ids, self.palette),
                biomes=nbt.Compound(palette=nbt.List[nbt.String](["minecraft:plains"])),
            ))
        chunk = nbt.File({
            "DataVersion": nbt.Int(VERSION), "xPos": nbt.Int(cx), "zPos": nbt.Int(cz),
            "yPos": nbt.Int(-4), "Status": nbt.String("minecraft:full"),
            "InhabitedTime": nbt.Long(0), "LastUpdate": nbt.Long(0),
            "isLightOn": nbt.Byte(0), "sections": sections,
            "structures": nbt.Compound(starts=nbt.Compound(), References=nbt.Compound()),
            "block_entities": nbt.List[nbt.Compound](), "block_ticks": nbt.List[nbt.Compound](),
            "fluid_ticks": nbt.List[nbt.Compound](),
        })
        stream = BytesIO()
        chunk.write(stream)
        return zlib.compress(stream.getvalue())

    def save(self, output):
        output.mkdir(parents=True, exist_ok=False)
        folder = output / WORLD / "region"
        folder.mkdir(parents=True)
        make_level().save(folder.parent / "level.dat", gzipped=True)
        regions = defaultdict(lambda: bytearray(8192))
        for cz in range(-9, 11):
            for cx in range(-9, 9):
                x, z = cx*16+144, cz*16+144
                local = self.blocks[:, z:z+16, x:x+16]
                if not local[4:].any() and (local[3] == self.states["grass_block"]).all():
                    continue
                compressed = self.chunk(cx, cz, local)
                payload = struct.pack(">IB", len(compressed)+1, 2) + compressed
                region = regions[cx//32, cz//32]
                size = (len(payload)+4095)//4096
                assert size < 256
                index = (cx % 32 + 32*(cz % 32))*4
                struct.pack_into(">I", region, index, (len(region)//4096 << 8) | size)
                region.extend(payload.ljust(size*4096, b"\0"))
        for (rx, rz), data in regions.items():
            (folder / f"r.{rx}.{rz}.mca").write_bytes(data)
        (output / "presets.json").write_text(json.dumps(catalog(), indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    World().save(parser.parse_args().output)
