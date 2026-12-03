> [!IMPORTANT]
> **This repository is a [*nanolized*](https://nanolize.github.io/nanolize-project-page/) rewrite of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp/tree/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d)** (`115deee8`).
> **−94.8% source tokens** excl. verbatim files (`8,820,651 → 462,473`; `−28.7%` across rewritten `src/` `648,656 → 462,473`) · **x86 CPU & CUDA core kept** · **104 / 104 frozen behavior checks pass** · **9 / 9 performance criteria pass** (`0.96×`–`1.82×` CPU speed)
>
> 👉 **Read [`README_NANO.md`](README_NANO.md)** for full nanolization metrics, verification evidence, benchmarks, differences from upstream, and known gaps, or view the **[interactive verification demo](https://nanolize.github.io/nanolize-project-page/results/llama-cpp/)**.
> The original upstream README is preserved below.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/cli/README.md)
- [completion](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/completion/README.md)
- [server](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md)
- [Text-to-speech (TTS) models](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/multimodal/tts.md)
- [GBNF grammars](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/grammars/README.md)

#### Development

- [How to build](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/build.md)
- [Running on Docker](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/docker.md)
- [Build on Android](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/android.md)
- [Multi-GPU usage](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/multi-gpu.md)
- [Performance troubleshooting](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/xcframework.md)
- [Completions](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/completions.md)
- [Models](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/models.md)
- [Release process](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
