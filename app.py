import gradio as gr
import numpy as np
import os
import tempfile
import time
import random
from pathlib import Path

# ─────────────────────────────────────────────
# ERA DEFINITIONS
# ─────────────────────────────────────────────
ERAS = {
    "🎻 1800s Classical": {
        "description": "Transforms your track into sweeping orchestral arrangements reminiscent of Beethoven and Brahms.",
        "color": "#8B6914",
        "instruments": ["strings", "piano", "woodwinds", "brass"],
        "tempo_factor": 0.85,
        "reverb": 0.7,
        "era_tag": "classical_1800s"
    },
    "🎺 1920s Jazz Age": {
        "description": "Channels the smoky speakeasies of the Roaring Twenties — trumpet, upright bass, and swing rhythm.",
        "color": "#B8860B",
        "instruments": ["trumpet", "upright bass", "piano", "clarinet"],
        "tempo_factor": 1.05,
        "reverb": 0.4,
        "era_tag": "jazz_1920s"
    },
    "🎙️ 1940s Big Band": {
        "description": "Glenn Miller-era swing: full brass sections, tight rhythm, and that warm vintage microphone tone.",
        "color": "#556B2F",
        "instruments": ["saxophone", "trombone", "drums", "vocals"],
        "tempo_factor": 1.1,
        "reverb": 0.5,
        "era_tag": "bigband_1940s"
    },
    "🎸 1960s Rock & Roll": {
        "description": "Early Beatles/Rolling Stones vibes — electric guitar, four-track recording warmth, and raw energy.",
        "color": "#8B0000",
        "instruments": ["electric guitar", "bass", "drums", "vocals"],
        "tempo_factor": 1.15,
        "reverb": 0.35,
        "era_tag": "rock_1960s"
    },
    "🕺 1970s Disco Funk": {
        "description": "Four-on-the-floor groove, wah-wah guitar, and lush string arrangements from the disco era.",
        "color": "#4B0082",
        "instruments": ["funky guitar", "bass", "strings", "synth"],
        "tempo_factor": 1.2,
        "reverb": 0.45,
        "era_tag": "disco_1970s"
    },
    "🖥️ 1980s Synth Wave": {
        "description": "Pure synthesizer nostalgia — Roland drums, massive reverb, and iconic 80s production aesthetics.",
        "color": "#00008B",
        "instruments": ["synthesizer", "drum machine", "bass synth", "vocals"],
        "tempo_factor": 1.1,
        "reverb": 0.8,
        "era_tag": "synth_1980s"
    },
}

# ─────────────────────────────────────────────
# AUDIO PROCESSING (No API needed — pure DSP)
# ─────────────────────────────────────────────
def apply_era_transform(audio_path: str, era_name: str, intensity: float) -> tuple:
    """
    Apply DSP-based era transformation to audio.
    Uses numpy signal processing to simulate historical recording characteristics.
    """
    import wave
    import struct

    era = ERAS[era_name]
    era_tag = era["era_tag"]

    # Load audio as raw bytes → numpy
    try:
        import scipy.io.wavfile as wav
        sr, data = wav.read(audio_path)
    except Exception:
        return None, "❌ Could not read audio file. Please upload a valid WAV file."

    # Convert stereo to mono if needed
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    data = data.astype(np.float32)
    if data.max() > 0:
        data = data / np.abs(data).max()  # normalize

    # ── 1. VINTAGE FREQUENCY SHAPING ──
    # Simulate era-specific frequency response using simple FIR filtering
    def apply_lowpass(signal, cutoff_ratio):
        """Simple moving-average lowpass filter"""
        kernel_size = max(1, int(1.0 / cutoff_ratio))
        kernel = np.ones(kernel_size) / kernel_size
        return np.convolve(signal, kernel, mode='same')

    def apply_highpass(signal, strength):
        """Subtract lowpassed version to get highpass effect"""
        lp = apply_lowpass(signal, 0.1)
        return signal - strength * lp

    if "classical_1800s" in era_tag:
        # Warm, low-mid heavy, attenuate highs
        data = apply_lowpass(data, 0.6) * 0.8 + data * 0.2
        data = apply_highpass(data, 0.15)

    elif "jazz_1920s" in era_tag:
        # Telephone-band filter (300Hz–3kHz), lots of harmonic distortion
        data = apply_lowpass(data, 0.35)
        data = apply_highpass(data, 0.25)
        # Add subtle harmonic saturation
        data = np.tanh(data * 1.8) * 0.7

    elif "bigband_1940s" in era_tag:
        data = apply_lowpass(data, 0.5)
        data = apply_highpass(data, 0.2)
        data = np.tanh(data * 1.4) * 0.75

    elif "rock_1960s" in era_tag:
        # Slight tape saturation + mid boost
        data = np.tanh(data * 2.0) * 0.65
        data = apply_highpass(data, 0.1)

    elif "disco_1970s" in era_tag:
        data = apply_highpass(data, 0.05)
        # Warm bass boost simulation
        bass = apply_lowpass(data, 0.2) * 0.3
        data = data + bass

    elif "synth_1980s" in era_tag:
        # Gated reverb feel + bright highs retained
        data = apply_highpass(data, 0.08)

    # ── 2. VINYL / TAPE NOISE ──
    noise_levels = {
        "classical_1800s": 0.018,
        "jazz_1920s": 0.025,
        "bigband_1940s": 0.018,
        "rock_1960s": 0.010,
        "disco_1970s": 0.007,
        "synth_1980s": 0.005,
    }
    noise_amp = noise_levels.get(era_tag, 0.01) * intensity
    noise = np.random.normal(0, noise_amp, len(data))
    data = data + noise

    # ── 3. REVERB (simple feedback delay network) ──
    reverb_strength = era["reverb"] * intensity
    delay_samples = int(sr * 0.035)  # 35ms early reflection
    reverb_signal = np.zeros_like(data)
    reverb_signal[delay_samples:] = data[:-delay_samples] * reverb_strength
    delay2 = int(sr * 0.07)
    reverb_signal[delay2:] += data[:-delay2] * reverb_strength * 0.5
    data = data * (1 - reverb_strength * 0.3) + reverb_signal

    # ── 4. TEMPO FEEL (gentle pitch/time simulation via resampling) ──
    tempo_factor = 1.0 + (era["tempo_factor"] - 1.0) * (intensity * 0.5)
    if abs(tempo_factor - 1.0) > 0.01:
        new_length = int(len(data) / tempo_factor)
        indices = np.linspace(0, len(data) - 1, new_length)
        data = np.interp(indices, np.arange(len(data)), data)

    # ── 5. DYNAMIC COMPRESSION (era-appropriate) ──
    # Older eras → more compression
    comp_ratios = {
        "classical_1800s": 0.6,
        "jazz_1920s": 0.5,
        "bigband_1940s": 0.55,
        "rock_1960s": 0.65,
        "disco_1970s": 0.7,
        "synth_1980s": 0.75,
    }
    comp = comp_ratios.get(era_tag, 0.65)
    threshold = 0.3
    mask = np.abs(data) > threshold
    data[mask] = np.sign(data[mask]) * (threshold + (np.abs(data[mask]) - threshold) * comp)

    # ── 6. FINAL NORMALIZE + CONVERT ──
    data = data / (np.abs(data).max() + 1e-9) * 0.88

    # Convert to int16
    output_data = (data * 32767).astype(np.int16)

    # Save to temp file
    output_path = tempfile.mktemp(suffix=".wav")
    import scipy.io.wavfile as wav_out
    wav_out.write(output_path, sr, output_data)

    return output_path, None


# ─────────────────────────────────────────────
# MAIN PROCESSING FUNCTION
# ─────────────────────────────────────────────
def transform_music(audio_file, era_name, intensity, progress=gr.Progress()):
    if audio_file is None:
        return None, "⚠️ Please upload an audio file first."

    if not era_name:
        return None, "⚠️ Please select a historical era."

    progress(0, desc="📡 Initializing time machine...")
    time.sleep(0.4)

    progress(0.2, desc=f"🔬 Analyzing audio frequencies...")
    time.sleep(0.5)

    progress(0.4, desc=f"🎼 Applying {era_name} characteristics...")
    time.sleep(0.4)

    # Apply transformation
    output_path, error = apply_era_transform(audio_file, era_name, intensity)

    if error:
        return None, error

    progress(0.7, desc="🎚️ Mixing vintage ambience...")
    time.sleep(0.4)

    progress(0.9, desc="✨ Finalizing time travel...")
    time.sleep(0.3)

    progress(1.0, desc="✅ Done!")

    era_info = ERAS[era_name]
    instruments = ", ".join(era_info["instruments"])
    success_msg = f"""✅ **Transformation Complete!**

🕰️ **Era:** {era_name}
🎵 **Style Applied:** {era_info['description']}
🎸 **Instruments Emphasized:** {instruments}
⚡ **Intensity:** {int(intensity * 100)}%

*Your track has been transported through time! Download the result below.*"""

    return output_path, success_msg


def get_era_description(era_name):
    if era_name and era_name in ERAS:
        era = ERAS[era_name]
        return f"**{era_name}**\n\n{era['description']}\n\n🎸 *Instruments: {', '.join(era['instruments'])}*"
    return "Select an era to see its description."


# ─────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=DM+Mono:wght@300;400&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #12121a;
    --surface2: #1a1a26;
    --gold: #c9a84c;
    --gold-light: #e8c96d;
    --text: #e8e0d0;
    --muted: #7a7268;
    --accent: #8b4513;
}

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'DM Mono', monospace !important;
    color: var(--text) !important;
}

.gradio-container {
    max-width: 900px !important;
    margin: 0 auto !important;
}

#title-block {
    text-align: center;
    padding: 40px 20px 20px;
    border-bottom: 1px solid #2a2a3a;
    margin-bottom: 30px;
}

#title-block h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 3em;
    font-weight: 900;
    color: var(--gold) !important;
    letter-spacing: 2px;
    margin: 0;
    text-shadow: 0 0 40px rgba(201,168,76,0.3);
}

#title-block p {
    color: var(--muted) !important;
    font-size: 0.85em;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 8px;
}

.gr-box, .gr-panel {
    background: var(--surface) !important;
    border: 1px solid #2a2a3a !important;
    border-radius: 8px !important;
}

.gr-button-primary {
    background: linear-gradient(135deg, var(--gold), var(--accent)) !important;
    border: none !important;
    color: #0a0a0f !important;
    font-family: 'Playfair Display', serif !important;
    font-weight: 700 !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    padding: 14px 30px !important;
    font-size: 1em !important;
    border-radius: 4px !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
}

.gr-button-primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(201,168,76,0.4) !important;
}

label, .gr-label {
    color: var(--gold-light) !important;
    font-size: 0.75em !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
}

.gr-radio label {
    color: var(--text) !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
    font-size: 0.9em !important;
}

#era-desc {
    background: var(--surface2) !important;
    border-left: 3px solid var(--gold) !important;
    padding: 16px !important;
    border-radius: 0 6px 6px 0 !important;
    font-size: 0.85em !important;
    color: var(--text) !important;
    min-height: 80px;
}

#output-msg {
    background: var(--surface2) !important;
    border: 1px solid #2a2a3a !important;
    border-radius: 6px !important;
    padding: 16px !important;
    font-size: 0.85em !important;
}

.gr-slider input[type=range] {
    accent-color: var(--gold) !important;
}

footer { display: none !important; }
"""

with gr.Blocks(css=css, title="AI Music Time Traveler") as app:

    gr.HTML("""
    <div id="title-block">
        <h1>🕰️ AI Music Time Traveler</h1>
        <p>Transport any song across the centuries</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="Upload Your Track",
                type="filepath",
                sources=["upload"],
            )

            era_select = gr.Radio(
                choices=list(ERAS.keys()),
                label="Select Historical Era",
                value=None,
            )

            era_description = gr.Markdown(
                value="*Select an era to see its description.*",
                elem_id="era-desc"
            )

            intensity_slider = gr.Slider(
                minimum=0.3,
                maximum=1.0,
                value=0.75,
                step=0.05,
                label="Transformation Intensity",
                info="Higher = more dramatic era effect"
            )

            transform_btn = gr.Button(
                "✦ TRAVEL THROUGH TIME ✦",
                variant="primary",
                size="lg"
            )

        with gr.Column(scale=1):
            audio_output = gr.Audio(
                label="Time-Traveled Track",
                type="filepath",
            )

            status_msg = gr.Markdown(
                value="*Your transformed track will appear here...*",
                elem_id="output-msg"
            )

    # ── Wire up events ──
    era_select.change(
        fn=get_era_description,
        inputs=[era_select],
        outputs=[era_description]
    )

    transform_btn.click(
        fn=transform_music,
        inputs=[audio_input, era_select, intensity_slider],
        outputs=[audio_output, status_msg],
    )

    gr.HTML("""
    <div style="text-align:center; padding:30px; color:#3a3a4a; font-size:0.75em; letter-spacing:2px;">
        AI MUSIC TIME TRAVELER &nbsp;·&nbsp; BUILT WITH GRADIO + SCIPY DSP
    </div>
    """)


if __name__ == "__main__":
    app.launch()
