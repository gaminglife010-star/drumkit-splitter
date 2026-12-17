"""Full song -> drum track (Demucs) -> kit pieces (MDX23C DrumSep)."""
import gc
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 44100
NAMES = {"kick": "kick", "snare": "snare", "toms": "toms",
         "hh": "hihat", "ride": "ride", "crash": "crash"}
SILENCE_PEAK = 0.003  # about -50 dBFS: treated as "not used in this song"


def load_audio(path):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    audio = audio[:, :2]
    if sr != SR:
        import librosa
        audio = librosa.resample(audio.T, orig_sr=sr, target_sr=SR).T
    return np.ascontiguousarray(audio, dtype=np.float32)


def save(path, audio):
    sf.write(str(path), audio, SR, subtype="FLOAT")  # float: never clips


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def extract_drums(audio, device):
    from demucs.api import Separator
    sep = Separator(model="htdemucs", device=device, shifts=1, overlap=0.25)
    _, stems = sep.separate_tensor(torch.from_numpy(audio.T.copy()), SR)
    return stems["drums"].cpu().numpy().T


def split_kit(drums, device, overlap):
    from mdxnet_infer import MDX23CInference
    model = MDX23CInference.from_pretrained("drumsep-6stem", device=device, progress=False)
    # batch_size=1 keeps memory low enough for 4 GB cards such as the GTX 1650
    return model.separate(drums, SR, batch_size=1, overlap=overlap, progress=False)


def _with_fallback(func, device, log):
    """Run on the GPU; if it runs out of memory, run again on the CPU."""
    try:
        return func(device)
    except RuntimeError as err:
        if device != "cuda" or "out of memory" not in str(err).lower():
            raise
        log("Graphics card is out of memory. Retrying on CPU (slower)...")
    _free()
    return func("cpu")


def process(song, out_root, drums_only=False, best=False, keep_all=False,
            use_cpu=False, log=print):
    song = Path(song)
    out = Path(out_root) / f"{song.stem} - drum kit"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and not use_cpu else "cpu"
    log("Using " + (torch.cuda.get_device_name(0) if device == "cuda" else "CPU"))

    audio = load_audio(song)
    if drums_only:
        drums = audio
    else:
        log("Step 1/2: getting the drums out of the song (first run downloads the model)...")
        drums = _with_fallback(lambda d: extract_drums(audio, d), device, log)
        save(out / "drums_all.wav", drums)
        _free()

    log("Step 2/2: splitting the kit (first run downloads about 400 MB)...")
    stems = _with_fallback(lambda d: split_kit(drums, d, 4 if best else 2), device, log)
    _free()

    for key, stem in stems.items():
        name = NAMES.get(key, key)
        if not keep_all and float(np.abs(stem).max()) < SILENCE_PEAK:
            log(f"  {name}: not found, skipped")
            continue
        save(out / f"{name}.wav", stem[: len(drums)])
        log(f"  saved {name}.wav")
    log(f"Done. Files are in: {out}")
    return out
