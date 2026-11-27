# Vocal Remover

Split a song into vocals and music, fully in your browser. No upload, no server.

- Separation: UVR MDX-Net "Inst HQ 3" ONNX model, run with ONNX Runtime Web (WebGPU, falls back to multi-threaded WebAssembly).
- Own STFT/iSTFT and chunking code in `dsp.js` (6144-point FFT, 1024 hop, 261120-sample chunks).
- Vocals = original minus the model's instrumental output.
- Export vocals, music, or both (ZIP) as 16-bit stereo 44.1 kHz WAV.
- Live mixer: slide vocals or music to zero for karaoke or acapella.

The model (about 67 MB) and the ONNX Runtime wasm are downloaded at deploy time by `.github/workflows/pages.yml`, so the repo stays small. In Settings > Pages, set Source to "GitHub Actions".

Credits: Ultimate Vocal Remover model repo (MIT), ONNX Runtime Web (MIT).
Licence of this code: MIT.
