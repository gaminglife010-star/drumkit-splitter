# Drum Kit Splitter

Splits a full song into kick, snare, toms, hi-hat, ride and crash (Windows).

## Build the EXE on GitHub
1. Upload these files to a new **public** repository (keep the `.github` folder).
2. Open the **Actions** tab, choose **Build Windows EXE**, click **Run workflow**.
3. When it finishes, open **Releases** and download every `DrumKitSplitter.zip.*` part.
4. Put the parts in one folder, open `.001` with [7-Zip](https://www.7-zip.org) and extract.
5. Run `DrumKitSplitter.exe`.

The first separation needs internet to download the AI models.
Windows may warn about an unknown publisher: choose "More info", then "Run anyway".

## Run from source instead
    pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt
    python app.py

## Licenses
The drum model (MDX23C DrumSep by aufr33 and jarredou) has no stated license.
Use this for personal work; get permission before selling it.
