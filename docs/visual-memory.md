# Learning visual appearance from experience

An owner can teach the twin that two places share colors and differ in structure. A copper-colored surface might have vertical fluting, horizontal courses or a fine, irregular grain. The visual memory encoder measures the direction and scale of changes in color. The generator combines the authorized observations and draws a fresh spatial arrangement from their fitted statistics.

## What an image contributes

The encoder normalizes image orientation, converts the colors to RGB and resamples the field of view to 128 by 128 samples. It quantizes the image to six or fewer representative colors and records each color's frequency. Each channel uses four bits. The encoder orders the colors by luminance, assigns each sample its color's cumulative midrank, and estimates a horizontal and vertical linear trend. A positive vertical trend indicates that brighter colors appear farther down the field.

The encoder removes this trend and groups the Fourier energy in seven frequency bands and eight undirected orientations. It quantizes the relative energy to 1,024 units. The descriptor has a fixed spectral dimension and a bounded color table. It discards phase and individual pixel coordinates. The aggregate color histogram, broad placement and repeated structure can still identify distinctive properties of a place. A single-color field can be reconstructed to its quantized color. Simple patterns can also be recognizable. The owner's recall and creation grants govern the respective uses of the summary. [Image and sound cues](sensory-cues.md)

## How the twin generates pixels

The generator reads the selected experience IDs from the current record set. Each usable experience requires a creation grant, a visual descriptor and a nonnegative or unspecified reaction. If the caller supplies weights, missing IDs receive zero weight. The generator fits the weighted color probabilities, directional energy and spatial trend. It draws new noise on a 128 by 128 lattice and matches its energy within each frequency and orientation band. It applies the fitted trend, resamples to the requested resolution and matches the color frequencies by rank. Random phases and the aggregate distribution permit variation across seeds. A uniform single-color source yields a uniform color.

Random-phase texture synthesis provides a precedent for generating texture from Fourier statistics. This implementation uses a binned spectrum, weighted episode-level fitting, a quantized color distribution and a coarse brightness trend. Boundaries, object identities and semantic scene composition generally require additional evidence. A texture sample depicts a statistical interpretation and carries the generated-image disclosure in its PNG metadata. [Galerne, Gousseau and Morel](https://doi.org/10.1109/TIP.2010.2052822)

## Python interface

```python
from PIL import Image

from aitwin.visual_memory import encode_visual, synthesize, visual_vector

with Image.open("consented-material.png") as source:
    descriptor = encode_visual(source)

record = {
    "id": "material-1",
    "uses": ["create"],
    "features": {"visual_memory": descriptor},
    "reaction": "positive",
}
report = synthesize([record], ["material-1"], "generated-material.png", seed=7)
appearance = visual_vector(descriptor)
```

The return value identifies every contributing experience, its normalized weight, the seed and the fitted statistics. `render_visual` takes the same inputs without a path and returns a Pillow image and the report in memory. `visual_vector` returns a 122-dimensional unit vector. Its components describe 64 broad color ranges, 56 orientation and frequency bands, and two signed trends. These features allow a preference learner to apply feedback to a new observation with similar appearance. They remain personal data.

`describe_visual(descriptor)` describes the dominant texture direction and the two most frequent color names. A terminal or screen reader can convey a difference such as “Vertical bands. Main colors are blue and brown.” The function reports mixed directions when the second circular moment of the undirected spectrum has magnitude below 0.35. Color names summarize quantized RGB values.

## Geometry and withdrawal checks

Two synthetic surfaces had the same two colors, equal color proportions, an 8-pixel stripe width and one common evidence ID. One image had vertical stripes. Transposing its pixels created the horizontal condition. Each compact JSON descriptor took 193 bytes. The generator received identical seeds and image dimensions across conditions. The metric divided the mean absolute horizontal pixel difference by the sum of horizontal and vertical differences. This quantity approaches one for vertical bands and zero for horizontal bands.

| Encoded surface | Median generated edge fraction across seeds 0 to 31 | Observed range |
| --- | ---: | ---: |
| Vertical stripes | 0.883 | 0.877 to 0.892 |
| Horizontal stripes | 0.115 | 0.108 to 0.128 |

The fixed regression tests exercise eight seeds, a broad brightness reversal, explicit reweighting, empty evidence and malformed descriptors. Removing an experience, revoking creation permission or marking an observation negative restores the output from the remaining observations at the same seed. The grant check reads the supplied snapshot. Applications must reload the vault when an owner changes permissions. A generated file exported earlier remains an independent artifact. [Regression cases](../tests/test_visual_memory.py)
