# Set-Side HDRI to Lights

Turn the sun, lamps and windows in an HDRI into real Blender lights, and take them out of the HDRI so nothing is lit twice. Objects get the same light as before, with shadows you can control and often less render noise.

**[Get it free on Blender Extensions](https://extensions.blender.org/add-ons/setside-hdri-to-lights/)**

Free and open source (GPL-3.0-or-later). Works with Blender 4.2 LTS and newer, in Cycles and EEVEE.

## Install

- **In Blender:** Edit > Preferences > Get Extensions, search for "HDRI to Lights", click Install.
- **From a file:** download the zip from its Blender Extensions page, then drag it into Blender, or use Preferences > Add-ons > Install from Disk.

## Quick start

1. Put your HDRI in the world (an Environment Texture into the Background).
2. Open the sidebar (N) > **Set-Side** tab > **HDRI to Lights**.
3. Click **Set Up From HDRI**.
4. Adjust **Strength**, **Shadow Softness** and **Warmth**. **Restore Original HDRI** puts everything back.

## Features

| Feature | What it does |
| --- | --- |
| Set Up From HDRI | Finds up to 5 bright sources (the strongest first) and makes a light for each: a sun lamp for the sun, area lights for lamps, windows and softboxes. |
| Sources taken out | Each source is painted out of a copy of the HDRI stored in your .blend, so nothing is lit twice. Your HDRI file isn't touched. |
| Measured colour | Each light gets the source's colour temperature. |
| Strength, Shadow Softness, Warmth | Brightness of the HDRI and lights together; size of the lights (sharper or softer shadows, same light); warmer or cooler overall. |
| Preview Lights | Outlines each source on the HDRI in an Image Editor. |
| Pick a light | Ctrl+Shift+Click a source in the Image Editor, or use the eyedropper on the HDRI behind your scene, to select its light. |
| Viewport labels | Each light's number, colour temperature and distance next to it. |
| Restore Original HDRI | Deletes the lights and puts the original HDRI back. |
| Working Space | Follows Blender 5's colour Working Space (Rec.709, Rec.2020, ACEScg). |

## Tips

- Use a true HDRI (EXR or HDR). 8-bit images can't hold the real brightness of the sun or lamps.
- No lights made? The HDRI may be evenly lit (overcast, or a big soft room). The HDRI on its own is then already the best light.
- The lights follow the panel. To keep a light where you put it, duplicate it (Shift+D) and move the copy.

## Problems or ideas

Please open an issue with your Blender version, what you did and what happened. The HDRI (or a link to it) helps most.

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE). © 2026 Set-Side.
