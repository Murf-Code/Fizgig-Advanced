# Blur NSFW samples (opt-in)

In Samples → Previews so far, switch on **Blur NSFW samples** (off by default).
Existing displayed sample images and newly generated samples are classified
automatically. Safe results are revealed, possible NSFW results remain blurred,
and unknown results remain obscured rather than being assumed safe. Click an
obscured sample to reveal it during the current page session.

No separate Image Prep setup is required. Existing local ONNX body detectors
are supported; when they cannot provide a complete result, the first scan
downloads the 16.8 MB MIT-licensed DeepGHS anime_rating MobileNetV3 SCE-dist
ONNX model and its label metadata from the pinned Hugging Face revision.
The files are retained under the detector models folder. Inference is CPU-only
and serialized; no image upload or trainer VRAM allocation. The fallback
conservatively blurs when the combined r15/r18 probability is at least 0.5.
The rating model is approximate and especially needs validation for furry
art and photorealistic samples. Download or inference failures are reported
beside the toggle and leave images obscured. Retry after a minute.

Only generated still-image samples are marked, including run history,
lightbox and visualiser. Dataset images, Caption Workbench, Image Prep,
video/audio samples, original files and exported files are unchanged.
This is a fallible display aid, not moderation or access control.
