# VRoid to Tower Unite

A Windows app that turns a VRoid Studio avatar (`.vrm`) into a Tower Unite player model.

**Download:** [`dist/VRoidToTowerUnite.exe`](dist/VRoidToTowerUnite.exe). It is one file with nothing to install.
Windows may show a SmartScreen warning because the file isn't code-signed.

## Use

1. Open the app and drop your `.vrm` on it (VRM 0.x and 1.0 both work).
2. Check the preview. The pose buttons move the exported skeleton, so what bends there is what bends in game.
3. Click **Export for Tower Unite** and pick a folder.
4. In Tower Unite: **Workshop Editor > Player Model/Item Creation > My Imports > Player Model > Import**, and pick the exported `.dae`.
5. Set each material's Transparency as listed in the app and in `HOW TO IMPORT.txt`.

Step 4 can't be automated: the importer that makes Tower's own `.model` files only exists inside the game.

## What it does

| Tower Unite needs | What the app does |
| --- | --- |
| The official v3 skeleton, with its bone names and angles | Fits that skeleton to your avatar. Every bone length comes from the avatar, so proportions don't change. Arms, legs and fingers are rotated slightly into Tower's T-pose. |
| Weights on those bones only | Humanoid weights are carried over as they are. Hair, skirt and accessory weights go to the body bone they hang from. |
| No clipping between clothes and skin | VRoid stacks layers less than a millimetre apart. Skin that is always covered is removed, and covered skin near hems and openings is tucked in up to a few millimetres. Turn off with "Remove surface hidden under clothes". |
| At most 30,000 vertices | Removes parts nobody can see: transparent triangles, covered skin and the inside of a closed mouth. If that isn't enough, it merges doubles (same place, same material, same spot of the texture), then thins out hair, and only then simplifies the rest. The face is kept intact where possible, and remaining vertices keep their exact weights. The app counts vertices the way Unreal Engine is expected to, which is more than the file holds, and won't export an avatar that is over the limit. |
| Real lighting, which shows VRoid's large triangles | Rounds off hands, neck, collarbone and shoulders with vertices that are left over. Turn off with "Smooth hands, neck and shoulders". |
| At most 10 materials | Merges the smallest ones into a texture atlas, or arranges them the way you choose (see below). |
| No facial animation | Uses the avatar's neutral expression. |
| One-sided surfaces | Adds inner faces to cloth and hair where they can be seen. |
| `<Material>_Diffuse.png` / `_Normal.png`, square, power of two | Bakes colour tints and writes the files next to the `.dae`. |

## Removing parts and choosing which materials are merged

Untick a part under **Materials** to remove everything made of that material. The app starts over from the `.vrm`, so skin that was covered by it comes back, unless VRoid Studio had already deleted it when exporting.

In Tower Unite, effects such as glow or shine apply to a whole material. The same list decides what shares one:

- **On its own**: the part gets a Tower material to itself.
- **Group A, B, ...**: parts in the same group share one material, and nothing else joins them.
- **Auto**: the app fits the part into whatever is left of the 10 materials.

Point at a row to highlight that part on the avatar. Choices that would go over the limit are greyed out.

## Making parts see-through

The percentage next to each part under **Materials** makes it see-through, up to 90%. Tower Unite only lets you pick a
Transparency mode; how see-through something is comes from its texture, so the app writes it there. In Tower, set such a
material to **Translucent**, as listed after the export.

- What is underneath, such as skin under a sheer dress, is kept instead of being removed as hidden.
- Tower draws Translucent materials without shading, and may get the order wrong where several overlap.
- Solid parts never end up in the same material, unless you put them in the same group.

## Spring bones

Hair and skirts **do not swing** in Tower Unite. The [official guide](https://www.towerunite.com/guides/wk_creatingcharacters_v3.html)
says "At the moment you cannot add extra bones", and spring bones are extra bones. They follow the head, chest or legs instead.
"Keep spring bones (experimental)" exports them anyway, in case an update adds support. Expect the import to fail until then.

Facial expressions, MToon shading and outlines are not carried over either.

## Command line

`vroid2tower-cli.exe avatar.vrm [output folder]` does the same thing. Run it with `--help` for options, including `--preview sheet.png`.
To arrange materials: `--list-materials`, then for example `--remove Socks --own Tops --group Shoes,Bottoms --see-through Skirt=40`.

## Build

Needs Rust. On Linux, also `g++-mingw-w64-x86-64`:

```
rustup target add x86_64-pc-windows-gnu
cargo build --release --target x86_64-pc-windows-gnu
cargo test --no-default-features
```

`src/rig_data.rs` holds the official skeleton's rest pose. If Pixeltail updates the rig, regenerate it with `tools/dump_rig.py`.
