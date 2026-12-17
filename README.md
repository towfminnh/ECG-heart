# TDM ECG

TDM ECG is a research platform for analysing 12-lead electrocardiograms. It gives ECG researchers and software developers a way to try a pretrained model, inspect its errors, and test an API integration without setting up the model themselves.

**Website** [tdm-ecg.japanwest.cloudapp.azure.com](https://tdm-ecg.japanwest.cloudapp.azure.com/)

## What’s ready

- A Vietnamese and English website that plots all 12 leads from a public PTB-XL recording and shows the model’s five scores and thresholds.
- A Fold-10 evaluation with results by label and a verified case where the model missed HYP.
- A team workspace and prediction API with scoped keys, usage tracking, and quotas per organisation.

## Tech stack

Python, FastAPI, ONNX Runtime on CPU, and PostgreSQL. The frontend uses HTML, CSS, and JavaScript. Docker Compose and Caddy run the site on an Azure Linux VM.

## Next development priorities

The next phase focuses on bringing 12-lead ECG inference closer to where signals are collected.

- **Edge AI** — Prototype offline inference on local gateways or edge computers. Compare prediction scores and labels against the current ONNX CPU baseline and measure latency and memory use.
- **Embedded AI** — Evaluate whether the ECG pipeline can run on resource-constrained hardware. Measure how model quantization affects prediction quality, memory use, and inference time on the target device.
