# Set-Side HDRI to Lights
# Finds the bright sources in the world's HDRI (sun, windows, softboxes, lamps),
# turns each into a matching Blender light, and takes them out of the HDRI so the
# scene isn't lit twice. The HDRI keeps the fill and reflections; the key lights
# become editable, and a rig turns the HDRI and its lights together.

import json
import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import analysis as A

MAX_LIGHTS = 5

COLLECTION_NAME = "Set-Side HDRI Lights"
RIG_NAME = "HDRI Rig"
TAG = "setside_h2l"            # custom property marking our rig, lights and images
ANALYSE_WIDTH = 2048           # analysis resolution; removal runs at full resolution
SUN_BELOW = math.radians(2.0)  # sources narrower than this become Sun lights
LUX_PER_WATT = 683.0           # Blender's convention for white light
FAR_DISTANCE = 200.0           # where 'infinitely far' area lights sit (m)


# ---------------------------------------------------------------------------
# World helpers
# ---------------------------------------------------------------------------

def world_nodes(world):
    """(environment texture node, background node) of a world, or (None, None)."""
    if not world or not world.use_nodes or not world.node_tree:
        return None, None
    nt = world.node_tree
    for bg in nt.nodes:
        if bg.type != 'BACKGROUND':
            continue
        sock = bg.inputs["Color"]
        if sock.is_linked and sock.links[0].from_node.name == "SetSide Warmth":
            sock = sock.links[0].from_node.inputs[0]
        if sock.is_linked and sock.links[0].from_node.type == 'TEX_ENVIRONMENT':
            return sock.links[0].from_node, bg
    for n in nt.nodes:
        if n.type == 'TEX_ENVIRONMENT':
            return n, None
    return None, None


def mapping_node(env):
    """The Mapping node feeding the environment texture, if any."""
    sock = env.inputs["Vector"]
    if sock.is_linked and sock.links[0].from_node.type == 'MAPPING':
        return sock.links[0].from_node
    return None


def ensure_mapping(world, env):
    nt = world.node_tree
    mp = mapping_node(env)
    if mp:
        return mp
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = env.location + Vector((-500, 0))
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = env.location + Vector((-250, 0))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    return mp


def mapping_warning(mp):
    """Text if the Mapping node does anything we can't follow (only Z rotation is)."""
    if not mp:
        return ""
    loc = mp.inputs["Location"]
    rot = mp.inputs["Rotation"]
    sca = mp.inputs["Scale"]
    if loc.is_linked or rot.is_linked or sca.is_linked:
        return "the HDRI's Mapping node is driven by other nodes"
    off = (any(abs(v) > 1e-5 for v in loc.default_value)
           or any(abs(v) > 1e-5 for v in rot.default_value[:2])
           or any(abs(v - 1.0) > 1e-5 for v in sca.default_value))
    return "the HDRI's Mapping node has a tilt, offset or scale; only its Z rotation is followed" if off else ""


def mapping_sign(mp):
    """How the Mapping node's Z rotation relates to the turn of the HDRI."""
    return 1.0 if mp and mp.vector_type == 'TEXTURE' else -1.0


def original_of(img):
    """The image our lights-removed copy was made from (stored as a pointer; older files: a name)."""
    if img is None:
        return None
    v = img.get("original")
    if isinstance(v, bpy.types.Image):
        return v
    if isinstance(v, str):
        return bpy.data.images.get(v)
    return None


def original_image(env):
    """The HDRI the user chose (not our copy with the lights removed)."""
    img = env.image
    if img and img.get(TAG):
        return original_of(img) or img
    return img


def _space_names():
    """The colour space names this Blender's OCIO config offers."""
    try:
        return [i.identifier for i in
                bpy.types.ColorManagedInputColorspaceSettings.bl_rna.properties['name'].enum_items]
    except Exception:
        return []


def _maths_space(name):
    """Which of our three RGB spaces a config's colour space name means (studio configs name
    them their own way: 'ACES - ACEScg', 'Utility - Linear - sRGB', 'lin_rec709')."""
    if name in A.TO_709:
        return name
    n = (name or "").lower()
    if "acescg" in n or ("ap1" in n and "lin" in n):
        return 'ACEScg'
    if "2020" in n and "lin" in n:
        return 'Linear Rec.2020'
    return 'Linear Rec.709'


def _linear_names(target):
    """Config names that hold linear RGB in our space `target`, best first."""
    out = []
    for n in _space_names():
        low = n.lower()
        if any(k in low for k in ("encoded", "gamma", "log", "xyz", "2065", "ap0", "display", "p3", "adobe")):
            continue
        if target == 'ACEScg' and _maths_space(n) == 'ACEScg':
            out.append(n)
        elif target == 'Linear Rec.2020' and "2020" in low and "lin" in low:
            out.append(n)
        elif target == 'Linear Rec.709' and "lin" in low and ("709" in low or "srgb" in low):
            out.append(n)
    return out


def set_space(cs, scene=None, linear709=False):
    """Set colour space settings `cs` to linear RGB: the working space, or Rec.709 for files from
    disk. Works with Blender's own config and with studio OCIO configs; returns False (and leaves
    Blender's choice) if the config has no such space."""
    target = 'Linear Rec.709' if linear709 else working_space(scene)
    tries = []
    if not linear709:
        sset = getattr(scene, "setside_h2l", None) if scene is not None else None
        choice = getattr(sset, "colour_space", 'AUTO') if sset is not None else 'AUTO'
        actual = getattr(getattr(bpy.data, "colorspace", None), "working_space", None)
        if choice == 'AUTO' and actual:
            tries.append(actual)
    tries += [target] + _linear_names(target)
    for name in tries:
        try:
            cs.name = name
            return True
        except TypeError:
            continue
    return False


def tag_linear(img, scene=None):
    """Mark an image we wrote (working-space RGB) so Blender reads it back unchanged."""
    set_space(img.colorspace_settings, scene)


def mark_linear_709(img):
    """A float image from disk holds linear Rec.709."""
    set_space(img.colorspace_settings, linear709=True)


def image_pixels(img, decode=True):
    """An image's RGB as floats, rows bottom-up. 8-bit images hold encoded values: they are
    decoded to scene-linear (decode=False gives the stored values)."""
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgb = buf.reshape(h, w, 4)[..., :3].copy()
    if decode and not img.is_float:
        rgb = decode_8bit(rgb, img.colorspace_settings.name)
    return rgb


def decode_8bit(rgb, space):
    """8-bit values in a display colour space to linear working-space RGB (primaries other than
    Rec.709/sRGB are treated as Rec.709: close enough for lighting)."""
    name = space.lower()
    if any(k in name for k in ("linear", "non-color", "raw", "xyz", "acescg", "aces2065")):
        return rgb
    rgb = np.clip(rgb, 0.0, 1.0)
    if "1886" in name or "2.4" in name:
        lin = rgb ** 2.4
    elif "2.2" in name:
        lin = rgb ** 2.2
    elif "1.8" in name:
        lin = rgb ** 1.8
    else:                                 # sRGB, Display P3, Filmic/AgX sRGB looks and the like
        lin = A.srgb_to_linear(rgb)
    return A.from_709(lin).astype(np.float32)


def save_linear_exr(rgb, path, scene):
    """Write a 32-bit linear EXR in the working space. Image.save() would sRGB-encode the floats,
    so the render output settings are used, and put back exactly afterwards."""
    h, w, _ = rgb.shape
    st = scene.render.image_settings
    has_media = hasattr(st, "media_type")                  # Blender 5: image / multilayer / video
    names = (["media_type"] if has_media else []) + ["file_format", "color_depth", "exr_codec",
                                                     "color_management"]
    keep = {n: getattr(st, n) for n in names}
    lcs = getattr(st, "linear_colorspace_settings", None)
    keep_cs = lcs.name if lcs is not None and lcs.name else None
    tmp = None
    try:
        if has_media:
            st.media_type = 'IMAGE'
        st.file_format = 'OPEN_EXR'
        st.color_depth = '32'
        st.exr_codec = 'ZIP'
        st.color_management = 'OVERRIDE'
        if lcs is not None:
            set_space(lcs, scene)                          # the file holds working-space RGB
        tmp = bpy.data.images.new("setside_h2l_tmp", w, h, alpha=True, float_buffer=True)
        px = np.concatenate([rgb, np.ones((h, w, 1), np.float32)], -1)
        tmp.pixels.foreach_set(px.ravel())
        tmp.save_render(path, scene=scene)
    finally:
        if tmp is not None:
            bpy.data.images.remove(tmp)
        for n in names:                                      # media type first, then the rest
            try:
                setattr(st, n, keep[n])
            except (TypeError, AttributeError):
                pass
        if keep_cs:
            try:
                lcs.name = keep_cs
            except TypeError:
                pass


# ---------------------------------------------------------------------------
# Rig
# ---------------------------------------------------------------------------

def scene_collection(scene):
    """This scene's own add-on collection, if it has one."""
    s = getattr(scene, "setside_h2l", None)
    col = getattr(s, "collection", None) if s is not None else None
    if col is not None and col.name in bpy.data.collections and col.name in scene.collection.children:
        return col
    return None


def find_rig(scene):
    col = scene_collection(scene)
    pool = col.all_objects if col is not None else scene.objects
    for ob in pool:
        if ob.get(TAG) == "rig" and ob.library is None:
            if col is None and any(scene_collection(o) is not None and ob.name in scene_collection(o).all_objects
                                   for o in bpy.data.scenes if o != scene):
                continue                     # another scene's rig that happens to be linked here
            return ob
    return None


def rig_lights(rig):
    if not rig:
        return []
    return sorted((c for c in rig.children if c.type == 'LIGHT' and c.get(TAG)),
                  key=lambda o: o.get("index", 0))


def get_collection(scene):
    """This scene's add-on collection, made (and linked) if needed. Each scene gets its own."""
    s = scene.setside_h2l
    col = scene_collection(scene)
    if col is None:
        taken = {scene_collection(o) for o in bpy.data.scenes if o != scene}
        old = bpy.data.collections.get(COLLECTION_NAME)    # files from before 0.5.1
        if old is not None and old not in taken and old.name in scene.collection.children:
            col = old
        else:
            col = bpy.data.collections.new(COLLECTION_NAME)
            scene.collection.children.link(col)
        s.collection = col
    return col


def add_rotation_driver(world, mp, rig, nt=None):
    nt = nt or world.node_tree
    path = f'nodes["{mp.name}"].inputs[2].default_value'
    try:
        nt.driver_remove(path, 2)
    except TypeError:
        pass
    fc = nt.driver_add(path, 2)
    drv = fc.driver
    drv.type = 'SCRIPTED'
    v = drv.variables.new()
    v.name = "r"
    v.type = 'SINGLE_PROP'
    v.targets[0].id_type = 'OBJECT'
    v.targets[0].id = rig
    v.targets[0].data_path = "rotation_euler[2]"
    drv.expression = "r" if mapping_sign(mp) > 0 else "-r"   # simple expression: no Python needed


def remove_rotation_driver(world, mp):
    if not (world and world.node_tree and mp):
        return
    keep = mp.inputs["Rotation"].default_value[2]
    try:
        world.node_tree.driver_remove(f'nodes["{mp.name}"].inputs[2].default_value', 2)
    except TypeError:
        pass
    mp.inputs["Rotation"].default_value[2] = keep


# ---------------------------------------------------------------------------
# Light values
# ---------------------------------------------------------------------------

def working_space(scene=None):
    """Blender's scene-linear space: the blend file's Working Space (Blender 5.0+), unless set by hand."""
    s = getattr(scene, "setside_h2l", None) if scene is not None else None
    choice = getattr(s, "colour_space", 'AUTO') if s is not None else 'AUTO'
    if choice != 'AUTO':
        return choice
    cs = getattr(bpy.data, "colorspace", None)
    if cs is not None and getattr(cs, "working_space", None):
        return _maths_space(cs.working_space)
    # Blender 4.x: no Working Space setting. A config without Blender's own linear space is a
    # studio (ACES) config, whose scene-linear space is ACEScg
    names = _space_names()
    if names and 'Linear Rec.709' not in names and any(_maths_space(n) == 'ACEScg' for n in names):
        return 'ACEScg'
    return 'Linear Rec.709'


def settings(scene):
    s = scene.setside_h2l
    A.set_working_space(working_space(scene))
    return s


def light_on(ob, scene):
    return 1.0


def fill_level(scene):
    return 1.0


WARMTH_NODE = "SetSide Warmth"


def warmth_tint(w):
    """Colour multiplier for Warmth w (-1 cool .. +1 warm), luminance 1."""
    if abs(w) < 1e-6:
        return (1.0, 1.0, 1.0)
    t = np.asarray(A.kelvin_to_rgb(6500.0 - 3000.0 * w), float) / np.asarray(A.kelvin_to_rgb(6500.0), float)
    t = t / float(t @ A.LUMA)
    return tuple(float(c) for c in t)


def colour_tint(s):
    """Warmth times the plate's white balance (from the grey ball), as one multiplier."""
    t = np.asarray(warmth_tint(s.warmth), float) * np.asarray(getattr(s, "balance", (1, 1, 1)), float)
    return tuple(float(c) for c in t)


def ensure_warmth_node(world, env, bg):
    """A Multiply between the HDRI and the Background, for Warmth."""
    nt = world.node_tree
    node = nt.nodes.get(WARMTH_NODE)
    if node is None:
        node = nt.nodes.new("ShaderNodeVectorMath")
        node.name = node.label = WARMTH_NODE
        node.operation = 'MULTIPLY'
        node.inputs[1].default_value = (1.0, 1.0, 1.0)
        node.location = env.location + Vector((180, -120))
    nt.links.new(env.outputs["Color"], node.inputs[0])
    nt.links.new(node.outputs[0], bg.inputs["Color"])
    return node


def remove_warmth_node(world):
    if not (world and world.node_tree):
        return
    nt = world.node_tree
    node = nt.nodes.get(WARMTH_NODE)
    if node is None:
        return
    src = node.inputs[0].links[0].from_socket if node.inputs[0].is_linked else None
    dsts = [l.to_socket for l in node.outputs[0].links]
    nt.nodes.remove(node)
    if src is not None:
        for d in dsts:
            nt.links.new(src, d)


def light_distance(ob):
    """How far the light sits from the capture point (m); None = infinitely far."""
    if ob.setside_h2l_far:
        return None
    return max(0.01, ob.setside_h2l_distance)


def refresh(scene):
    """Write strength, levels, colours, softness and distances to the lights and the world.

    Each light keeps what the HDRI measured: its direction, its angular size and the
    light it gives at the capture point (irradiance). Whatever its distance, it is sized
    to look as big as it did, and powered to give the same light at the capture point."""
    rig = find_rig(scene)
    if not rig:
        return
    s = settings(scene)
    tint = colour_tint(s)
    release_duplicates(rig)
    for ob in rig_lights(rig):
        ld = ob.data
        irr = float(ob["irr"]) * s.strength * light_on(ob, scene)
        w = float(ob["w"]) * s.softness
        h = float(ob["h"]) * s.softness
        col = tuple(ob["base_colour"])
        # warmth: tint, keeping each channel's strength exact (colour max 1, power carries the rest)
        ct = [c * t for c, t in zip(col, tint)]
        k = max(max(ct), 1e-9)
        col = tuple(c / k for c in ct)
        irr *= k
        d = Vector(ob["dir"]).normalized()
        dist = light_distance(ob)
        if dist is None and ob["small"]:
            if ld.type != 'SUN':
                ld.type = 'SUN'
                ld = ob.data          # the light's Python type changes with its type
            ld.angle = min(math.pi, max(w, h))
            ld.energy = irr                              # W/m2 == the HDRI's units
            ob.location = d * 50.0
        else:
            if ld.type != 'AREA':
                ld.type = 'AREA'
                ld = ob.data
            ld.shape = 'RECTANGLE'
            r = float(rig.get("far_distance", FAR_DISTANCE)) if dist is None else dist
            sx = max(0.005, 2 * r * math.tan(min(w, 3.0) / 2))
            sy = max(0.005, 2 * r * math.tan(min(h, 3.0) / 2))
            n = Vector(ob.get("normal", (0.0, 0.0, 0.0)))
            if dist is not None and n.length > 0.5:
                # on a known surface: face the way the surface faces, and undo the
                # foreshortening seen from the capture point
                n.normalize()
                cos = max(0.2, n.dot(-d))
                m = Vector(ob["major"])
                tilt = -d - n.dot(-d) * n
                if tilt.length > 1e-6 and abs(m.normalized().dot(tilt.normalized())) > 0.7:
                    sx /= cos
                else:
                    sy /= cos
                ld.size, ld.size_y = sx, sy
                ld.energy = math.pi * irr * r * r / cos
                ob.location = d * r + n * 0.005
                ld.color = col
                aim_on_surface(ob, n, m)
                continue
            ld.size, ld.size_y = sx, sy
            # irradiance at the capture point = radiance x solid angle, and
            # Cycles area light radiance = P / (pi A), so P = pi x irradiance x r^2
            ld.energy = math.pi * irr * r * r
            ob.location = d * r
        ld.color = col
        aim(ob, d, Vector(ob["major"]))
    env, bg = world_nodes(scene.world)
    if bg is not None and "base_strength" in rig:
        bg.inputs["Strength"].default_value = float(rig["base_strength"]) * s.strength * fill_level(scene)
    if scene.world and scene.world.node_tree:
        wn = scene.world.node_tree.nodes.get(WARMTH_NODE)
        if wn is not None:
            wn.inputs[1].default_value = tint


def far_distance(scene):
    """How far away 'infinitely far' lights go: 200 m, or 50 x the scene's size if that is more,
    so they never end up inside a big set."""
    r = 0.0
    for ob in scene.objects:
        if ob.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT', 'VOLUME', 'CURVES', 'POINTCLOUD'} \
                and not ob.get(TAG):
            for c in ob.bound_box:
                r = max(r, (ob.matrix_world @ Vector(c)).length)
    return min(20000.0, max(FAR_DISTANCE, 50.0 * r))      # capped: float precision in the renderer


def release_duplicates(rig):
    """A light copied by hand (Shift+D) is the user's own: it stops following the panel."""
    scene = rig.users_scene[0] if rig.users_scene else None
    listed = set()
    s = getattr(scene, "setside_h2l", None) if scene is not None else None
    if s is not None and "items" in s.bl_rna.properties:      # Pro's light list
        for it in s.items:
            if it.light is not None:
                listed.add(it.light.name)
    seen = set()
    for ob in sorted(rig_lights(rig), key=lambda o: (o.name not in listed, len(o.name), o.name)):
        i = ob.get("index")
        if i in seen:
            mw = ob.matrix_world.copy()
            del ob[TAG]
            ob.parent = None
            ob.matrix_world = mw
            ob.name = ob.name.replace("HDRI Light", "Light")
            if ob.data.users > 1:            # Alt+D copy: give it its own light, so the panel leaves it
                ob.data = ob.data.copy()
        seen.add(i)




def _refresh(self, context):
    refresh(context.scene)


def aim(ob, d, major):
    """Point a light back along its direction, its long side along the source's."""
    q = (-d).to_track_quat('-Z', 'Y')
    ob.rotation_mode = 'QUATERNION'
    m = major - major.dot(d) * d
    if m.length < 1e-6:
        ob.rotation_quaternion = q
        return
    m.normalize()
    ang = (q @ Vector((1, 0, 0))).angle(m)
    best = None
    for a in (ang, -ang):
        qq = Quaternion(-d, a) @ q
        score = (qq @ Vector((1, 0, 0))).dot(m)
        if best is None or score > best[0]:
            best = (score, qq)
    ob.rotation_quaternion = best[1]


def aim_on_surface(ob, n, major):
    """Light faces along the surface normal n, its long side along the source's."""
    q = n.to_track_quat('-Z', 'Y')
    m = major - major.dot(n) * n
    ob.rotation_mode = 'QUATERNION'
    if m.length < 1e-6:
        ob.rotation_quaternion = q
        return
    m.normalize()
    ang = (q @ Vector((1, 0, 0))).angle(m)
    best = None
    for a in (ang, -ang):
        qq = Quaternion(n, a) @ q
        score = (qq @ Vector((1, 0, 0))).dot(m)
        if best is None or score > best[0]:
            best = (score, qq)
    ob.rotation_quaternion = best[1]


def make_light(light, index, strength, col):
    rgb = np.clip(np.array(light["rgb_energy"], float), 0, None) * strength
    top = float(rgb.max()) or 1e-9
    colour = tuple(float(c) for c in rgb / top)
    name = f"HDRI Light {index:02d}"
    small = max(light["width"], light["height"]) < SUN_BELOW
    ld = bpy.data.lights.new(name, 'SUN' if small else 'AREA')
    ob = bpy.data.objects.new(name, ld)
    col.objects.link(ob)
    ob[TAG] = "light"
    ob["index"] = index
    ob["irr"] = top                       # brightest channel of the light at the capture point
    ob["base_colour"] = colour
    ob["w"] = float(light["width"])
    ob["h"] = float(light["height"])
    ob["dir"] = tuple(float(c) for c in light["direction"])
    ob["mid"] = tuple(float(c) for c in light.get("middle", light["direction"]))
    ob["major"] = tuple(float(c) for c in light["major_axis"])
    ob["small"] = bool(small)
    ob["share"] = float(light["share"])
    ob["peak"] = float(light["peak"])
    k, duv = A.colour_temperature(light["colour"])
    ob["kelvin"] = int(k)
    ob["duv"] = float(duv)
    ob.setside_h2l_far = True
    ob.setside_h2l_distance = 3.0
    return ob



def _light_changed(self, context):
    refresh(context.scene)


def luma(c):
    return float(np.asarray(c[:3], float) @ A.LUMA)


def colour_words(ob):
    """'5600 K', '3200 K, green tint' or 'coloured light'."""
    k, duv = ob.get("kelvin", 0), ob.get("duv", 0.0)
    if not k:
        return "coloured light"
    tint = ""
    if duv > 0.006:
        tint = ", green tint"
    elif duv < -0.006:
        tint = ", magenta tint"
    return f"{k} K{tint}"




# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------





class SETSIDE_H2L_Settings(bpy.types.PropertyGroup):
    strength: bpy.props.FloatProperty(
        name="Strength", default=1.0, min=0.0, soft_max=4.0, update=_refresh,
        description="Brightness of the HDRI and its lights together")
    softness: bpy.props.FloatProperty(
        name="Shadow Softness", default=1.0, min=0.01, soft_max=10.0, update=_refresh,
        description="Size of the lights: lower for sharper shadows, higher for softer. "
                    "The amount of light stays the same")
    show_details: bpy.props.BoolProperty(name="Show Lights", default=True)
    collection: bpy.props.PointerProperty(type=bpy.types.Collection, options={'HIDDEN'},
                                          description="This scene's HDRI Lights collection")
    show_labels: bpy.props.BoolProperty(
        name="Labels in Viewport", default=True,
        description="Show each light's number, colour temperature and distance next to it in the viewport")
    warmth: bpy.props.FloatProperty(
        name="Warmth", default=0.0, min=-1.0, max=1.0, update=_refresh,
        description="Warm up (+) or cool down (-) the HDRI and all its lights together")




# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def _remove_object(ob):
    """Delete an object of ours with its mesh/light data, and any materials and animation only it used."""
    data = ob.data
    mats = list(getattr(data, "materials", []) or [])
    acts = [a.action for a in (ob.animation_data, getattr(data, "animation_data", None)) if a and a.action]
    bpy.data.objects.remove(ob)
    if data is not None and data.users == 0:
        if isinstance(data, bpy.types.Mesh):
            bpy.data.meshes.remove(data)
        elif isinstance(data, bpy.types.Light):
            bpy.data.lights.remove(data)
    for m in mats:
        if m is not None and m.users == 0:
            bpy.data.materials.remove(m)
    for a in {a.name: a for a in acts}.values():       # one action can animate object and data
        try:
            if a.users == 0:
                bpy.data.actions.remove(a)
        except ReferenceError:
            pass


def clear_rig(scene, put_back=True):
    """Delete the rig and its lights; optionally put the original HDRI back."""
    rig = find_rig(scene)
    world = scene.world
    env, bg = world_nodes(world)
    # this rig's light textures (another scene's rig keeps its own)
    textures = set()
    for ob in rig_lights(rig):
        im = bpy.data.images.get(ob.get("texture", ""))
        if im is not None and im.get(TAG) == "texture":
            textures.add(im)
        nt = getattr(ob.data, "node_tree", None)
        for n in (nt.nodes if nt else []):
            if n.type == 'TEX_IMAGE' and n.image is not None and n.image.get(TAG) == "texture":
                textures.add(n.image)
    if rig:
        if bg is not None and "base_strength" in rig:
            bg.inputs["Strength"].default_value = float(rig["base_strength"])
        if world is not None and "sun_threshold" in rig and hasattr(world, "sun_threshold"):
            world.sun_threshold = float(rig["sun_threshold"])
        for ob in rig_lights(rig):
            for c in list(ob.children):
                if c.get(TAG) == "card":
                    _remove_object(c)
            _remove_object(ob)
        bpy.data.objects.remove(rig)
    # lights and cards left behind if the rig was deleted by hand
    col = scene_collection(scene)
    for ob in list(col.all_objects if col is not None else []):
        if ob.get(TAG) in {"light", "card"} and ob.library is None:
            _remove_object(ob)
    for im in textures:
        if im.users == 0:
            bpy.data.images.remove(im)
    if env is not None:
        mp = mapping_node(env)
        remove_rotation_driver(world, mp)
        img = env.image
        if put_back and img is not None and img.get(TAG):
            orig = original_of(img)
            if orig:
                env.image = orig
            if img.users == 0:
                bpy.data.images.remove(img)
    remove_warmth_node(world)
    shared = col is not None and sum(1 for o in bpy.data.scenes if col.name in o.collection.children) > 1
    if col is not None and not col.objects and not col.children and not shared:
        bpy.data.collections.remove(col)        # a Linked Copy scene still uses it otherwise




class SETSIDE_OT_hdri_to_lights(bpy.types.Operator):
    """Find the bright sources in the world's HDRI and turn them into lights,
    taking them out of the HDRI so the scene isn't lit twice"""
    bl_idname = "setside.hdri_to_lights"
    bl_label = "Extract Lights"
    bl_options = {'REGISTER', 'UNDO'}

    keep_placement: bpy.props.BoolProperty(
        default=True, options={'HIDDEN', 'SKIP_SAVE'},
        description="Put the lights back in the room, on the ground or on the scan, as before")

    @classmethod
    def poll(cls, context):
        env, _ = world_nodes(context.scene.world)
        return env is not None and env.image is not None

    def execute(self, context):
        scene = context.scene
        s = settings(scene)
        world = scene.world
        env, bg = world_nodes(world)
        img = original_image(env)
        if img is None or not img.has_data and not img.filepath:
            self.report({'ERROR'}, "The world's Environment Texture has no image")
            return {'CANCELLED'}
        if img.size[0] == 0 or img.size[1] == 0:
            self.report({'ERROR'}, f'"{img.name}" can\'t be read: is the file missing? ({img.filepath})')
            return {'CANCELLED'}
        mine = find_rig(scene)
        other = next((o for o in bpy.data.scenes if o != scene and o.world == world and find_rig(o) is not None
                      and find_rig(o) is not mine), None)     # a Linked Copy shares our rig: that's fine
        if other is not None:
            self.report({'ERROR'}, f'This world is also used by the scene "{other.name}", which has HDRI lights. '
                        "Give this scene its own copy of the world first (World properties, new copy)")
            return {'CANCELLED'}
        if not img.is_float:
            self.report({'WARNING'}, f'"{img.name}" is not an HDR image: its lights will be too dim')

        # find the lights first: if none are found, the current setup is left as it is
        rgb = image_pixels(img)
        small, _ = A.downsample(rgb, ANALYSE_WIDTH)
        kw = dict(max_lights=MAX_LIGHTS, sensitivity=6.0, merge_deg=6.0, min_share=0.01)
        lights, labels, info = A.analyse(small, **kw)
        if not lights:
            self.report({'WARNING'}, "No lights stand out in this HDRI: it may be evenly lit (overcast)")
            return {'CANCELLED'}

        # keep the user's rotation, strength and (Pro) per-light settings if we're extracting again
        old = find_rig(scene)
        rotation = old.rotation_euler[2] if old else None
        base_strength = float(old["base_strength"]) if old and "base_strength" in old else (
            bg.inputs["Strength"].default_value if bg is not None else 1.0)
        sun_threshold = old.get("sun_threshold") if old else getattr(world, "sun_threshold", None)
        clear_rig(scene)
        env, bg = world_nodes(world)

        # remove the sources at full resolution and keep the result in the .blend
        rest = A.remove_sources(rgb, labels)
        base = bpy.path.clean_name(os.path.splitext(img.name)[0])
        path = os.path.join(bpy.app.tempdir or os.path.dirname(bpy.data.filepath) or ".",
                            f"{base}_lights_removed.exr")
        save_linear_exr(rest, path, scene)
        del rest
        new = bpy.data.images.load(path, check_existing=False)
        new.name = f"{img.name} (lights removed)"
        tag_linear(new, scene)
        new.pack()
        new.filepath = "//" + os.path.basename(path)
        new[TAG] = "remainder"
        new["original"] = img
        img.use_fake_user = True  # the original stays in the file for Restore
        try:
            os.remove(path)
        except OSError:
            pass
        env.image = new

        # rig: the HDRI's own frame, turned to follow its Mapping node
        mp = ensure_mapping(world, env)
        warn = mapping_warning(mp)
        col = get_collection(scene)
        rig = bpy.data.objects.new(RIG_NAME, None)
        rig.empty_display_type = 'SPHERE'
        rig.empty_display_size = 2.0
        col.objects.link(rig)
        rig[TAG] = "rig"
        rig["image"] = img.name
        rig["share"] = float(info["E_lights"] / max(info["E_total"], 1e-12))
        rig["clipped"] = bool(info["clipped"])
        rig["place_guess"] = A.guess_place(small)
        rig["max_dir"] = info["max_dir"]
        rig["base_strength"] = float(base_strength)
        rig["e_up"] = float(info["e_up"]) * float(base_strength)   # light on an upward face (luminance)
        rig["e_up_rgb"] = info["e_up_rgb"]                          # same, per channel, raw HDRI
        rig["far_distance"] = far_distance(scene)
        rig["kw"] = json.dumps({k: (list(map(list, v)) if k == "seeds" else v) for k, v in kw.items()})
        if sun_threshold is not None:
            rig["sun_threshold"] = float(sun_threshold)
        if hasattr(world, "sun_threshold"):
            world.sun_threshold = 1e6  # EEVEE: don't pull a second sun out of the HDRI
        if rotation is None:
            rotation = mapping_sign(mp) * mp.inputs["Rotation"].default_value[2]
        rig.lock_rotation = (True, True, False)
        rig.lock_location = (False, False, False)   # the rig sits at the capture point
        rig.lock_scale = (True, True, True)

        strength = float(base_strength)
        for i, light in enumerate(lights, 1):
            ob = make_light(light, i, strength, col)
            ob.parent = rig
        rig.rotation_euler[2] = rotation
        add_rotation_driver(world, mp, rig)
        if bg is not None:
            ensure_warmth_node(world, env, bg)
        del rgb
        refresh(scene)

        msg = f"Made {len(lights)} light{'s' if len(lights) != 1 else ''} from {img.name} " \
              f"({rig['share'] * 100:.0f}% of its light)"
        if info["clipped"]:
            self.report({'WARNING'}, msg + ". The HDRI's brightest point is dim: the sun may have "
                        "been clipped when it was shot, so the lights will be soft patches of sky")
        elif warn:
            self.report({'WARNING'}, msg + "; " + warn)
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


PREVIEW_NAME = "HDRI Lights Preview"
PREVIEW_COLOURS = [(1, 0.2, 0.2), (0.2, 1, 0.2), (0.3, 0.5, 1), (1, 0.9, 0.1), (1, 0.3, 1),
                   (0.1, 1, 1), (1, 0.6, 0.1), (0.7, 0.4, 1)]


def show_in_image_editor(context, image):
    for area in (context.screen.areas if context.screen else []):
        if area.type == 'IMAGE_EDITOR':
            area.spaces.active.image = image
            return True
    return False


class SETSIDE_OT_h2l_preview(bpy.types.Operator):
    """Show the HDRI with an outline round each light that Extract Lights would make,
    in an Image Editor (open one to see it)"""
    bl_idname = "setside.h2l_preview"
    bl_label = "Preview Lights"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        env, _ = world_nodes(context.scene.world)
        return env is not None and env.image is not None

    def execute(self, context):
        scene = context.scene
        s = settings(scene)
        env, _ = world_nodes(scene.world)
        img = original_image(env)
        rgb = image_pixels(img)
        small, _ = A.downsample(rgb, ANALYSE_WIDTH)
        del rgb
        kw = dict(max_lights=MAX_LIGHTS)
        lights, labels, info = A.analyse(small, **kw)
        h, w, _ = small.shape
        L = small @ A.LUMA
        k = 0.25 / max(float(np.median(L)), 1e-6)
        x = small * k
        pic = np.clip(x / (1 + x) * 1.4, 0, 1) ** (1 / 2.2)
        for i in range(1, labels.max() + 1):
            m = labels == i
            edge = A.dilate(m, 2) & ~m
            pic[edge] = PREVIEW_COLOURS[(i - 1) % len(PREVIEW_COLOURS)]
        prev = bpy.data.images.get(PREVIEW_NAME)
        if prev is None or tuple(prev.size) != (w, h):
            if prev is not None:
                bpy.data.images.remove(prev)
            prev = bpy.data.images.new(PREVIEW_NAME, w, h)
        prev[TAG] = "preview"
        prev["original"] = img.name
        prev.pixels.foreach_set(np.concatenate([pic, np.ones((h, w, 1), np.float32)], -1).astype(np.float32).ravel())
        prev.update()
        shown = show_in_image_editor(context, prev)
        self.report({'INFO'}, f"{len(lights)} light{'s' if len(lights) != 1 else ''} would be made, "
                    f"{info['E_lights'] / max(info['E_total'], 1e-12) * 100:.0f}% of the HDRI's light"
                    + ("" if shown else f'. Open an Image Editor and pick "{PREVIEW_NAME}" to see them'))
        return {'FINISHED'}


class SETSIDE_OT_h2l_pick(bpy.types.Operator):
    """Click a light in the HDRI shown in the Image Editor: selects the light made from it"""
    bl_idname = "setside.h2l_pick"
    bl_label = "Pick Light in HDRI"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        sp = context.space_data
        if not (context.area and context.area.type == 'IMAGE_EDITOR' and sp.image is not None):
            return False
        env = world_nodes(context.scene.world)[0]
        return sp.image.get(TAG) in {"preview", "remainder"} or (env is not None and sp.image == original_image(env))

    def invoke(self, context, event):
        u, v = context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
        return self.pick(context, u % 1.0, v)

    def pick(self, context, u, v):
        if not 0.0 <= v <= 1.0:
            return {'CANCELLED'}
        scene = context.scene
        d = Vector(tuple(float(c) for c in A.dir_from_uv(np.array(u), np.array(v))))
        rig = find_rig(scene)
        best, ang = None, math.inf
        for ob in rig_lights(rig):
            a = d.angle(Vector(ob["dir"]))
            limit = max(math.radians(4.0), 0.6 * max(float(ob["w"]), float(ob["h"])))
            if a < limit and (best is None or a < ang):
                best, ang = ob, a
        if best is not None:
            for o in context.selected_objects:
                o.select_set(False)
            best.select_set(True)
            context.view_layer.objects.active = best
            self.report({'INFO'}, f"Selected {best.name}")
            return {'FINISHED'}
        self.report({'INFO'}, "No light there")
        return {'CANCELLED'}




def texture_direction(scene, world_dir):
    """A world direction as a direction in the HDRI's own frame."""
    rig = find_rig(scene)
    if rig is not None:
        return (rig.matrix_world.to_3x3().inverted() @ world_dir).normalized()
    env, _ = world_nodes(scene.world)
    mp = mapping_node(env) if env else None
    if mp is None:
        return world_dir.normalized()
    mz = mp.inputs["Rotation"].default_value[2]
    # same turn as the rig would get (rotation = mapping_sign x the Mapping node's Z)
    return (Matrix.Rotation(mapping_sign(mp) * mz, 3, 'Z').inverted() @ world_dir).normalized()


class SETSIDE_OT_h2l_pick_viewport(bpy.types.Operator):
    """Click a light in the HDRI behind your scene (in Rendered or Material Preview) to select
    the light made from it"""
    bl_idname = "setside.h2l_pick_viewport"
    bl_label = "Pick in Viewport"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'VIEW_3D' and \
            world_nodes(context.scene.world)[0] is not None

    def invoke(self, context, event):
        context.window_manager.modal_handler_add(self)
        context.area.header_text_set("Click a light in the HDRI. Esc or right-click to cancel")
        context.window.cursor_modal_set('EYEDROPPER')
        return {'RUNNING_MODAL'}

    def finish(self, context):
        context.area.header_text_set(None)
        context.window.cursor_modal_restore()

    def modal(self, context, event):
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            self.finish(context)
            return {'CANCELLED'}
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            # the view under the mouse (each view of a quad view has its own)
            region = next((r for r in context.area.regions if r.type == 'WINDOW'
                           and r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height), None)
            self.finish(context)
            if region is None or region.data is None:
                return {'CANCELLED'}
            x, y = event.mouse_x - region.x, event.mouse_y - region.y
            from bpy_extras import view3d_utils
            wd = view3d_utils.region_2d_to_vector_3d(region, region.data, (x, y))
            return self.pick_direction(context, wd)
        return {'PASS_THROUGH'}       # orbit, pan and zoom still work while picking

    def pick_direction(self, context, world_dir):
        d = texture_direction(context.scene, Vector(world_dir))
        u, v = A.uv_from_dir(np.array(tuple(d)))
        return SETSIDE_OT_h2l_pick.pick(self, context, float(u), float(v))



class SETSIDE_OT_h2l_setup(bpy.types.Operator):
    """One click: find the lights and take them out of the HDRI, so the scene is lit by real lights"""
    bl_idname = "setside.h2l_setup"
    bl_label = "Set Up From HDRI"
    bl_options = {'REGISTER', 'UNDO'}


    @classmethod
    def poll(cls, context):
        env, _ = world_nodes(context.scene.world)
        return env is not None and env.image is not None

    def invoke(self, context, event):
        return self.execute(context)


    def execute(self, context):
        scene = context.scene
        r = bpy.ops.setside.hdri_to_lights(keep_placement=False)    # Set Up places them itself
        if r != {'FINISHED'}:
            return {'CANCELLED'}
        rig = find_rig(scene)
        n = len(rig_lights(rig))
        self.report({'INFO'}, f"Set up {n} light{'s' if n != 1 else ''}. Fine-tune below")
        return {'FINISHED'}



class SETSIDE_OT_hdri_restore(bpy.types.Operator):
    """Delete the extracted lights and put the original HDRI back"""
    bl_idname = "setside.hdri_restore"
    bl_label = "Restore Original HDRI"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        scene = context.scene
        if find_rig(scene) is not None:
            return True
        env = world_nodes(scene.world)[0]      # the rig was deleted by hand: still put the HDRI back
        return env is not None and env.image is not None and env.image.get(TAG) == "remainder"

    def execute(self, context):
        clear_rig(context.scene)
        self.report({'INFO'}, "Original HDRI restored")
        return {'FINISHED'}




# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------



def hints(context, rig):
    """Short tips for the moment they're needed."""
    out = []
    shading = getattr(context.space_data, "shading", None)
    if shading is not None and (shading.type in {'SOLID', 'WIREFRAME'} or
                                (shading.type == 'MATERIAL' and not shading.use_scene_lights)):
        out.append(("Lights don't show in this view:", "switch to Rendered view"))
    if rig is None:
        return out
    if rig.get("clipped"):
        out.append(("The sun looks clipped in this HDRI:", "its light will be too weak"))
    return out



def draw_distance(layout, ob):
    row = layout.row(align=True)
    row.prop(ob, "setside_h2l_far", text="Far", toggle=True)
    sub = row.row(align=True)
    sub.active = not ob.setside_h2l_far
    sub.prop(ob, "setside_h2l_distance", text="Distance")


# ---------------------------------------------------------------------------
# Viewport labels and the distance handle
# ---------------------------------------------------------------------------

_label_handle = None


def light_label(ob):
    k = ob.get("kelvin", 0)
    col = f"{k} K" if k else "colour"
    where = "far" if ob.setside_h2l_far else f"{ob.setside_h2l_distance:.1f} m"
    return f"{ob['index']}  {col}  {where}"


def draw_labels():
    context = bpy.context
    scene = context.scene
    if not hasattr(scene, "setside_h2l") or not settings(scene).show_labels:
        return
    rig = find_rig(scene)
    if rig is None:
        return
    import blf
    from bpy_extras import view3d_utils
    region, rv3d = context.region, context.region_data
    if region is None or rv3d is None:
        return
    sp = context.space_data
    if sp is not None and getattr(sp, "overlay", None) is not None and not sp.overlay.show_overlays:
        return
    font = 0
    blf.size(font, 12 * context.preferences.view.ui_scale)
    origin = rig.matrix_world.translation
    for ob in rig_lights(rig):
        if ob.hide_get():
            continue
        if ob.setside_h2l_far:
            # draw far lights a few metres out along their direction, where you can see them
            p = origin + (rig.matrix_world.to_3x3() @ Vector(ob["dir"])).normalized() * 5.0
        else:
            p = ob.matrix_world.translation
        xy = view3d_utils.location_3d_to_region_2d(region, rv3d, p)
        if xy is None:
            continue
        text = light_label(ob)
        blf.color(font, 0.0, 0.0, 0.0, 0.7)
        blf.position(font, xy.x + 9, xy.y - 1, 0)
        blf.draw(font, text)
        c = ob.data.color
        blf.color(font, min(1, c[0] * 0.5 + 0.5), min(1, c[1] * 0.5 + 0.5), min(1, c[2] * 0.5 + 0.5), 1.0)
        blf.position(font, xy.x + 8, xy.y, 0)
        blf.draw(font, text)


class SETSIDE_GGT_h2l_distance(bpy.types.GizmoGroup):
    """An arrow from the capture point to the selected light: drag it to change the
    light's distance (its brightness at the capture point stays the same)"""
    bl_idname = "SETSIDE_GGT_h2l_distance"
    bl_label = "HDRI Light Distance"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'3D', 'PERSISTENT'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.get(TAG) == "light" and not ob.setside_h2l_far and \
            ob.parent is not None

    def setup(self, context):
        gz = self.gizmos.new("GIZMO_GT_arrow_3d")
        gz.draw_style = 'BOX'
        gz.color = (1.0, 0.75, 0.2)
        gz.alpha = 0.7
        gz.color_highlight = (1.0, 0.9, 0.5)
        gz.alpha_highlight = 1.0
        gz.use_draw_offset_scale = True
        self.arrow = gz
        self.target = None

    def draw_prepare(self, context):
        ob = context.active_object
        rig = ob.parent
        d = (rig.matrix_world.to_3x3() @ Vector(ob["dir"])).normalized()
        q = d.to_track_quat('Z', 'Y')
        m = q.to_matrix().to_4x4()
        m.translation = rig.matrix_world.translation
        self.arrow.matrix_basis = m
        if self.target is not ob:
            self.arrow.target_set_prop("offset", ob, "setside_h2l_distance")
            self.target = ob



class SETSIDE_PT_hdri_to_lights(bpy.types.Panel):
    bl_label = "HDRI to Lights"
    bl_idname = "SETSIDE_PT_hdri_to_lights"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Set-Side"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        s = settings(scene)
        env, bg = world_nodes(scene.world)
        rig = find_rig(scene)

        if env is None or env.image is None:
            layout.label(text="The world has no HDRI.", icon='INFO')
            layout.label(text="Add an Environment Texture", icon='BLANK1')
            layout.label(text="in the World's shader nodes.", icon='BLANK1')
            return
        img = original_image(env)
        layout.label(text=img.name, icon='WORLD')

        layout.operator(SETSIDE_OT_h2l_setup.bl_idname, icon='SHADERFX')
        row = layout.row(align=True)
        row.operator(SETSIDE_OT_hdri_to_lights.bl_idname,
                     text="Extract Again" if rig else "Extract Lights", icon='LIGHT_SUN')
        row.operator(SETSIDE_OT_h2l_preview.bl_idname, text="", icon='HIDE_OFF')
        row.operator(SETSIDE_OT_h2l_pick_viewport.bl_idname, text="", icon='EYEDROPPER')
        if not rig:
            return

        lights = rig_lights(rig)
        tips = hints(context, rig)
        if tips:
            box = layout.box()
            for a, b in tips:
                box.label(text=a, icon='INFO')
                box.label(text=b, icon='BLANK1')
        info = layout.column(align=True)
        info.label(text=f"{len(lights)} light{'s' if len(lights) != 1 else ''}, "
                        f"{rig.get('share', 0) * 100:.0f}% of the HDRI's light", icon='CHECKMARK')
        if rig.get("clipped"):
            info.label(text="Brightest point is dim: the sun", icon='ERROR')
            info.label(text="may have been clipped in the HDRI", icon='BLANK1')
        warn = mapping_warning(mapping_node(env))
        if warn:
            info.label(text="Mapping: only Z rotation is followed", icon='ERROR')

        col = layout.column(align=True)
        col.prop(rig, "rotation_euler", index=2, text="Rotation")
        col.prop(s, "strength")
        col.prop(s, "softness")
        col.prop(s, "warmth", slider=True)
        layout.prop(s, "show_labels")

        box = layout.box()
        for ob in lights:
            kind = "Sun" if ob.data.type == 'SUN' else "Area"
            box.label(text=f"{kind} {ob['index']}  ·  {ob.get('share', 0) * 100:.0f}% of the light"
                           f"  ·  {colour_words(ob)}",
                      icon='LIGHT_SUN' if kind == "Sun" else 'LIGHT_AREA')
            draw_distance(box, ob)

        layout.label(text="The lights follow this panel: set them here.", icon='INFO')
        layout.label(text="Shift+D a light to make a copy of your own", icon='BLANK1')
        layout.label(text="Pick a light: the eyedropper above,", icon='INFO')
        layout.label(text="or Ctrl+Shift+Click in an Image Editor", icon='BLANK1')
        layout.operator(SETSIDE_OT_hdri_restore.bl_idname, icon='LOOP_BACK')




classes = [
    SETSIDE_H2L_Settings,
    SETSIDE_OT_hdri_to_lights,
    SETSIDE_OT_hdri_restore,
    SETSIDE_OT_h2l_preview,
    SETSIDE_OT_h2l_pick,
    SETSIDE_OT_h2l_pick_viewport,
    SETSIDE_OT_h2l_setup,
    SETSIDE_PT_hdri_to_lights,
    SETSIDE_GGT_h2l_distance,
]


addon_keymaps = []
_msgbus_owner = object()






# Free and Pro share class and setting names, so only one may be registered at a time.
# Pro takes over if both are enabled; Free comes back if Pro is switched off.
EDITION = "free"
_active = False
_parked = False


def _other_edition():
    import sys
    for m in list(sys.modules.values()):
        d = getattr(m, "__dict__", None)        # look in the module itself: some modules answer any name
        if isinstance(d, dict) and d.get("_SETSIDE_H2L") is True and d.get("EDITION", EDITION) != EDITION:
            return m
    return None


_SETSIDE_H2L = True


def register():
    global _active
    other = _other_edition()
    if EDITION == "free" and other is not None and getattr(other, "_active", False):
        global _parked
        _parked = True           # Pro hands back to us if it is switched off
        print("SetSide HDRI to Lights: the Pro edition is enabled, so the Free edition stays off")
        return
    if EDITION == "pro" and other is not None and getattr(other, "_active", False):
        other.unregister()
        other._parked = True
        print("SetSide HDRI to Lights: Pro is taking over from the Free edition")
    _active = True
    _register()


def _register():
    for c in classes:
        bpy.utils.register_class(c)
    global _label_handle
    if _label_handle is None:
        _label_handle = bpy.types.SpaceView3D.draw_handler_add(draw_labels, (), 'WINDOW', 'POST_PIXEL')
    kc = bpy.context.window_manager.keyconfigs.addon if bpy.context.window_manager else None
    if kc:
        km = kc.keymaps.new(name="Image", space_type='IMAGE_EDITOR')
        kmi = km.keymap_items.new(SETSIDE_OT_h2l_pick.bl_idname, 'LEFTMOUSE', 'PRESS', ctrl=True, shift=True)
        addon_keymaps.append((km, kmi))
    bpy.types.Scene.setside_h2l = bpy.props.PointerProperty(type=SETSIDE_H2L_Settings)
    bpy.types.Object.setside_h2l_far = bpy.props.BoolProperty(
        name="Far", default=True, update=_light_changed,
        description="Keep this light infinitely far away, like the sun")
    bpy.types.Object.setside_h2l_distance = bpy.props.FloatProperty(
        name="Distance", default=3.0, min=0.05, soft_max=100.0, subtype='DISTANCE', unit='LENGTH',
        update=_light_changed,
        description="How far the light is from where the HDRI was shot. It is resized and its power "
                    "changed so it gives the same light there, and falls off naturally elsewhere")


def unregister():
    global _active
    if not _active:
        return
    _active = False
    _unregister()
    other = _other_edition()
    if EDITION == "pro" and other is not None and getattr(other, "_parked", False) \
            and other.__name__ in bpy.context.preferences.addons:
        other._parked = False
        try:
            other.register()        # give the scene back to the Free edition
        except Exception as e:
            print("SetSide HDRI to Lights: couldn't re-enable the Free edition:", e)


def _unregister():
    global _label_handle
    if _label_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_label_handle, 'WINDOW')
        _label_handle = None
    for km, kmi in addon_keymaps:
        try:
            km.keymap_items.remove(kmi)
        except (ReferenceError, RuntimeError):
            pass
    addon_keymaps.clear()
    for p in ("setside_h2l_far", "setside_h2l_distance", "setside_h2l_real_size"):
        if hasattr(bpy.types.Object, p):
            delattr(bpy.types.Object, p)
    del bpy.types.Scene.setside_h2l
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
