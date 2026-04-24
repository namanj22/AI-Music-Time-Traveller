# 🕰️ AI Music Time Traveler

Transform any modern song into a historical era style using AI-powered audio signal processing.

---

## 🎵 What It Does

Upload any WAV audio file and select a historical era:

| Era | Style |
|-----|-------|
| 🎻 1800s Classical | Orchestral, Beethoven-esque warmth |
| 🎺 1920s Jazz Age | Speakeasy brass, vinyl crackle |
| 🎙️ 1940s Big Band | Glenn Miller swing, warm mic tone |
| 🎸 1960s Rock & Roll | Four-track tape, raw electric energy |
| 🕺 1970s Disco Funk | Four-on-the-floor, wah-wah groove |
| 🖥️ 1980s Synth Wave | Roland drums, massive gated reverb |

Each transformation applies:
- **Era-appropriate frequency shaping** (telephone-band for 1920s, warm bass for 70s, etc.)
- **Vinyl/tape noise** calibrated to the decade
- **Reverb simulation** matching recording environments of the era
- **Dynamic compression** typical of era production standards
- **Subtle tempo feel** adjustments

---

## 🚀 Setup & Run (2 Minutes)

### Step 1 — Install Python
Make sure you have Python 3.9+ installed: https://python.org

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the app
```bash
python app.py
```

### Step 4 — Open in browser
The app will print a local URL like:
```
Running on local URL: http://127.0.0.1:7860
Running on public URL: https://xxxxxx.gradio.live  ← share this!
```

---

## 📁 Project Structure

```
music_time_traveler/
├── app.py              # Main application
├── requirements.txt    # Dependencies
└── README.md           # This file
```

---

## 🧠 How It Works (Technical)

The transformation pipeline applies 5 stages of DSP (Digital Signal Processing):

1. **Frequency Shaping** — FIR lowpass/highpass filters simulate era recording bandwidth limits
   - 1920s telephone band: 300Hz–3kHz (very narrow)
   - 1980s: Full spectrum retained (modern studio standard by then)

2. **Harmonic Saturation** — `tanh()` nonlinearity simulates tube/tape saturation
   - Older eras → more saturation (valve amplifiers, tube microphones)

3. **Noise Floor** — Gaussian noise added at era-calibrated amplitude
   - Shellac/vinyl records (1920s): ~2.5% noise floor
   - Digital (1980s): ~0.5% noise floor

4. **Reverb Simulation** — Feedback delay network with early reflections
   - Concert halls (1800s): 70% reverb
   - Dry studio (1960s): 35% reverb

5. **Dynamic Compression** — Soft-knee compression simulates era mixing style
   - Heavily compressed = older (limited dynamic range in recording)

---

## 🔮 Future Enhancements (for advanced version)

- Train a real **CycleGAN** on spectrograms from era-specific recordings
- Integrate **Suno AI** or **MusicGen** for full style transfer
- Add **MIDI export** for sheet music output
- Support **MP3/FLAC** input via `pydub`

---

## 📝 Portfolio Notes

This project demonstrates:
- Audio signal processing fundamentals (FFT, filtering, convolution)
- Python application development with modern UI (Gradio)
- Understanding of music production history and acoustic properties
- End-to-end ML-adjacent application design

---

*Built as part of AI/ML portfolio. Core DSP transformations written from scratch using NumPy and SciPy.*
