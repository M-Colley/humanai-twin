# Start a search with an image or sound

In **Recall and create** or **Personal activity**, open **Media cue** and choose a local image or WAV. You can add words or search with the media alone. Select both channels to look for observations with matching visual and sound summaries in the same approved record. The cue menu lets you replace or clear each channel. Locking the vault clears the current cues.

An observation needs the matching summary and the appropriate purpose grant. To retain visual or sound summaries when collecting an experience, choose the corresponding options during capture or review. A photo searches the coarse color and structure of earlier images. A sound searches energy in six broad frequency bands. The scores describe similarity between those summaries. [Visual memory](visual-memory.md) · [Sound memory](audio-memory.md)

```sh
uv run --locked aitwin recall --cue-image trail.png
uv run --locked aitwin recall "forest stream" --cue-image trail.png --cue-audio crossing.wav
uv run --locked aitwin journey --context "illustrating my walk" --cue-audio crossing.wav --output scene.png
uv run --locked aitwin contrast --context "illustrating my walk" --cue-image trail.png --output pair.zip --key-file private-key.json
```

**Recall** returns sources with active recall grants. **Create brief** and **Personal activity** use the same cue gate for sources with active creation grants. A negative reaction remains an exclusion from creation. For the desktop **Save scene PNG** renderer, use words for the forest or stream you want to depict. **Personal activity** and `journey` can also render a pattern from the approved visual summaries selected by an image or sound cue. A blind contrast holds the cue fixed in both arms. [Image generation](model.md#creation) · [Blinded study workflow](journey.md)

The cue works with the vault's current corrections, time filters, and permissions. Each added channel must pass its own gate. The cosine similarity cutoff is 0.88 for the visual summary and 0.82 for the sound summary. Passing scores are mapped from their cutoff to 1 and averaged with the text relevance when the owner supplies words. Existing owner feedback can reorder the eligible observations. These cutoffs come from episode-change heuristics. The evaluation measures controlled pattern matches. [Scoring implementation](../src/aitwin/sensory_cue.py) · [Evaluation](evaluation.md#rehearse-search-by-image-and-sound)

The app reads the chosen file locally and keeps an encoded summary in memory for the view. Saved observations retain their original descriptors and permissions. Generation records and blind packets publish selected evidence through their established release controls. The CLI accepts images up to 32 megapixels and mono PCM16 WAV files from 8 to 48 kHz. A sound cue needs at least 100 ms with measurable band energy. [Data lifecycle](privacy.md#where-data-goes)
