# Offline-first engineering plan

## Product requirement
A user must be able to start NECPRA AI, enter a supported prompt and receive a response while the device has no internet connection. The local inference path must not silently call a cloud model, web search, remote embedding service or telemetry endpoint.

## What works offline at each stage

### Developer training workstation
After Python, PyTorch and project dependencies have been installed, training reads a local dataset and writes a local checkpoint. No hosted AI endpoint is involved. Initial package installation may require internet; dependencies can be downloaded in advance and installed from a local wheelhouse for an air-gapped setup.

### Desktop inference
The local generation script loads a checkpoint from disk and runs on CPU or an available CUDA GPU. It makes no network requests. The checkpoint, tokenizer definition and compatible runtime must be present on the machine.

### Android and other constrained devices
The first transformer is a research baseline, not yet an Android-ready assistant. Before deployment we must:
1. measure parameter count, checkpoint size, peak RAM and tokens/second;
2. train and evaluate smaller model configurations;
3. evaluate quantisation and a mobile-compatible inference runtime;
4. package weights and tokenizer with the app or download them once for later offline use;
5. verify first launch, airplane mode, app restart and low-storage behaviour;
6. ensure model updates are optional and never block the installed model from running;
7. keep user data and local memory on-device unless the user explicitly enables sync.

## Offline versus current knowledge
An offline model can answer from what it learned during training and from approved information stored on the device. It cannot know new events or updated account data unless that information has been synced or provided locally. NECPRA features such as balances, stock counts and messages must read the app's local database or a trusted local service, not guess from language-model weights.

## Network boundaries
- Core text generation: no network.
- Local retrieval: no network when the index and documents are on-device.
- App actions: local authenticated application interfaces, with explicit confirmation for sensitive actions.
- Optional sync: clearly separated and not required for basic inference.
- Updates: user/app controlled; previous working model remains available during update.

## Offline acceptance tests
- Disable Wi-Fi and mobile data before launching.
- Generate a response from a locally stored checkpoint.
- Force-close and reopen the app in airplane mode.
- Confirm no DNS or HTTP request is made by the inference path.
- Confirm missing model files produce a clear local error, not an online fallback.
- Confirm local model updates do not erase the last known-good checkpoint.
