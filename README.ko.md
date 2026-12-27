<p align="center">
  <img src="docs/assets/hero_banner.jpg" alt="QuadForge — 단일 EXE 2D → All-Quad 3D 엔진" width="100%" />
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/lang-English-4E6340?style=flat-square" alt="English" /></a>
  <a href="README.ko.md"><img src="https://img.shields.io/badge/언어-한국어-6B7F52?style=flat-square" alt="한국어" /></a>
</p>

<p align="center">
  <a href="https://github.com/miniminiminiminin/quadforge/releases"><img src="https://img.shields.io/badge/release-v0.3.0-6B7F52?style=for-the-badge" alt="Release v0.3.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-4E6340?style=for-the-badge" alt="GPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/binary-단일%20EXE%20(46%20MB)-D97736?style=for-the-badge" alt="단일 EXE 46 MB" />
  <img src="https://img.shields.io/badge/deps-Python%20없음%20%7C%20Blender%20없음%20%7C%20cuBLAS%20없음-2D3748?style=for-the-badge" alt="외부 의존성 없음" />
</p>

<p align="center">
  <strong>2D 이미지 1장(또는 원본 3D 메시)만 넣으면 깔끔한 All-Quad · UV 전개 · 크랙 없는 PBR · 자동 리깅 · 애니메이션이 포함된 게임용 glTF 2.0 <code>.glb</code>를 한 번에 뽑아줍니다.</strong><br/>
  Python 설치 ❌ · Blender 설치 ❌ · 700 MB cuBLAS DLL ❌ — 46 MB <code>quadforge.exe</code> 파일 하나와 모델 가중치만 있으면 바로 돌아갑니다.
</p>

---

## 라이브 로봇 쇼케이스 (2D 이미지 → 애니메이션 All-Quad GLB)

아래 결과물은 **2D 일러스트 1장에서 `quadforge.exe` 명령어 한 줄로 끝까지 생성한 실제 결과**입니다 — **순수 7,328 Quads(`0` Tris)**, **1024×1024 크랙 없는 PBR 4종 텍스처**, **31개 조인트 `hard-surface` 리깅**, **60프레임 Rigid-FK 애니메이션(`walk`, `wave`)** 포함:

<p align="center">
  <img src="docs/assets/robot_showcase.gif" alt="QuadForge 로봇 턴테이블, 걷기, 손흔들기 쇼케이스" width="760" />
</p>

| 1. 2D 입력 이미지 | 2. All-Quad + PBR 턴테이블 | 3. Rigid-FK `walk` | 4. Rigid-FK `wave` |
| :---: | :---: | :---: | :---: |
| <img src="docs/assets/robot_input.jpg" width="190" /> | <img src="docs/assets/robot_turntable_preview.png" width="190" /> | <img src="docs/assets/robot_walk_preview.png" width="190" /> | <img src="docs/assets/robot_wave_preview.png" width="190" /> |
| 2D 콘셉트 아트 1장 | 7,328 Quads / 0 Tris · UV 분할 1.30× | 31 조인트 · `hard-surface` 고정 | 뼈 길이 왜곡 제로 (`1.000×`) |

---

## 왜 QuadForge인가요?

기존 AI-to-3D 파이프라인은 Unity·Unreal·Godot·Blender에 실제로 넣으려 할 때 항상 4가지에서 막힙니다:
1. **지옥 같은 환경 세팅** — Python 가상환경, PyTorch/CUDA 버전 충돌, 외부 Blender CLI 호출, 700 MB가 넘는 cuBLAS DLL 의존성.
2. **깨진 삼각형 수프 메시** — 100만 개 넘는 비다양체(non-manifold) 삼각형, 구멍, 떠다니는 파편, 엉망인 엣지 플로우.
3. **검은 UV 크랙과 심(Seam)** — 리토폴로지 메시에 텍스처를 단순 투영하면 어두운 이음새와 잘게 쪼개진 UV 아일랜드가 생김.
4. **녹아내리는 갑옷 & 고무 팔다리** — 일반 스키닝은 헬멧·흉갑을 찌그러뜨리고, 단순 리타겟팅은 팔다리 뼈 길이를 늘려버림.

**QuadForge**는 이 네 가지를 **단일 Rust + C++ + 네이티브 CUDA 실행 파일 하나** 안에서 전부 해결합니다:
- **외부 런타임 DLL 제로**: 자체 구현한 `sm_120` Tensor-Core FP16/BF16/TF32 + F32 + Batched SGEMM 라이브러리(`vendor/blas_shim/qf_gemm.cu`)로 `cublas64_13.dll` · `cublasLt64_13.dll`을 100% 대체하고, `cudart`와 8개 모델 스펙까지 바이너리에 내장했습니다.
- **네이티브 Blender `QuadriFlow` + Rust SDF 내장**: 워터타이트 256³ Surface Nets(`0.6초`) → OpenMP 멀티스레드 네이티브 `QuadriFlow`(`1.6초`) + 자동 좌우 대칭(X-symmetry) + 정확한 삼각형 Shrinkwrap.
- **네이티브 멀티스레드 `xatlas` + 크랙 없는 PBR 베이크**: `k=16` KD-tree 투영, 순수 Rust 검은 크랙 인페인팅, 양방향 필터, 28px BFS 보로노이 팽창, 반구 AO(`~1.5초`, UniRig 실행 중 CPU 병렬 중첩으로 **추가 대기 시간 0.0초**).
- **유연한 리깅 프리셋 + 엄격한 Rigid-FK**: 특정 캐릭터 좌표를 하드코딩하지 않고 `--rig-preset organic | hard-surface | mecha` 또는 커스텀 `--rig-rules <file.toml>`로 제어하며, 뼈 길이를 `1.000×` 그대로 유지하는 Rigid-FK 리타겟팅을 적용합니다.

---

## 빠른 시작 (3단계)

### 1단계 — `quadforge.exe` 다운로드
[**GitHub Releases**](https://github.com/miniminiminiminin/quadforge/releases)에서 **`quadforge-v0.3.0-windows-x64.zip`**(16.3 MB)을 받아 원하는 폴더(예: `C:\Tools\quadforge\`)에 압축을 푸세요.

- 압축을 풀면 **단일 실행 파일 `quadforge.exe` (46.4 MB)** + `LICENSE` + `README.md`만 들어 있습니다.
- AI 추론 단계(이미지→3D, 자동 리깅, 모션 생성) 요구사항: **Windows 10/11 x64 + NVIDIA GPU (RTX 40/50 시리즈, VRAM 12~16 GB 권장, 최신 NVIDIA 드라이버)**.
- 단독 메시 리토폴로지 / UV / PBR 베이크(`retopo`, `bake`, 또는 3D 메시 입력)는 **CPU만으로 GPU 없이도 동작**합니다!

### 2단계 — 모델 가중치 다운로드 및 폴더 세팅
`quadforge.exe` 바로 옆에 `models/` 폴더를 만들어 두면 **별도 옵션 없이 자동으로 모델을 찾습니다** (`<exe폴더>/models`, `./models`, `~/.cache/quadforge/models` 순서로 자동 탐색하며, `--models-dir` 또는 `QUADFORGE_MODELS_DIR` 환경변수로 다른 경로도 지정 가능):

```text
quadforge/
├── quadforge.exe
└── models/
    ├── trellis2/
    │   ├── trellis_2_int8_convrot.safetensors        # TRELLIS.2 512 디퓨전 (INT8 ConvRot)
    │   ├── dino_v3_vit_l.safetensors                 # DINOv3 ViT-L 이미지 인코더
    │   ├── trellis_2_shape_vae_bf16.safetensors      # TRELLIS.2 Shape VAE
    │   └── trellis_2_texture_vae_bf16.safetensors    # TRELLIS.2 Texture VAE
    ├── unirig/
    │   ├── skeleton-articulation-xl-256-repacked.safetensors
    │   └── skin-articulation-xl-repacked.safetensors
    └── unimate/
        ├── unimate_uniml3d_f60_v3_ema.safetensors    # UniMate 60프레임 모션 생성기
        └── flan-t5-base/
            ├── model.safetensors                     # Flan-T5-base 텍스트 인코더
            └── tokenizer.json                        # Flan-T5 Unigram 토크나이저
```

#### 모델 가중치 출처
| 단계 | 모델 | 원본 링크 | 자동 인식 파일명 패턴 |
| :--- | :--- | :--- | :--- |
| **이미지 → 3D** | **TRELLIS.2 512** | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) (ComfyUI / Safetensors 리팩) | `trellis_2*.safetensors`, `dino_v3*.safetensors`, `*shape_vae*.safetensors`, `*texture_vae*.safetensors` |
| **자동 리깅** | **UniRig** | [VAST-AI/UniRig](https://huggingface.co/VAST-AI/UniRig) | `*skeleton*repacked*.safetensors`, `*skin*repacked*.safetensors` |
| **텍스트 → 모션** | **UniMate + Flan-T5** | [UniMate](https://huggingface.co/models?search=unimate) & [google/flan-t5-base](https://huggingface.co/google/flan-t5-base) | `*unimate*.safetensors`, `flan-t5*/model.safetensors`, `*t5*tokenizer*.json` |

> **팁 (HuggingFace CLI로 Flan-T5 바로 받기):**
> ```powershell
> hf download google/flan-t5-base model.safetensors tokenizer.json --local-dir ./models/unimate/flan-t5-base
> ```

1초 만에 세팅 상태 확인하기:
```powershell
.\quadforge.exe doctor --json
# 이미 ComfyUI 등 다른 폴더에 모델이 있다면:
.\quadforge.exe --models-dir D:\MyModels doctor --json
```
모든 모델이 인식되면 `capabilities`의 `image_to_3d_trellis2`, `auto_rig_unirig`, `motion_unimate`, `mesh_retopo_and_pbr_bake`가 모두 `true`로 표시됩니다.

### 3단계 — 실행하기!

#### A. 풀 파이프라인: 2D 이미지 → All-Quad + 1024 PBR + 자동 리깅 + 걷기 애니메이션
```powershell
.\quadforge.exe run .\my_character.png `
  --out-dir .\out `
  --name hero `
  --target-faces 7000 `
  --tex-res 1024 `
  --rig --rig-preset hard-surface `
  --motion "walk:a person walks forward confidently" `
  --preview
```
`.\out\` 폴더에 생성되는 결과물:
- `hero.glb` — 바로 게임 엔진에 넣을 수 있는 glTF 2.0 바이너리 (All-Quad 메시 + 내장 1024 PBR 4종 + 스킨 + 애니메이션)
- `hero_allquad.obj` — Blender / Maya / ZBrush 편집용 순수 All-Quad 메시
- `hero_textures/` — `base_color.png`, `normal.png`, `metallic_roughness.png`, `occlusion.png`
- `hero_preview.png` — 3패널 검수 시트 (All-Quad 와이어프레임 + PBR 셰이딩 + 스켈레톤 오버레이)
- `hero_report.json` — 면수, 대칭 오차, UV 분할률, 아틀라스 활용률, 소요 시간 JSON 리포트

#### B. 빠른 정적 에셋: 2D 이미지 → All-Quad PBR GLB (~28초)
```powershell
.\quadforge.exe run .\my_prop.png --out-dir .\out --target-faces 5000 --preview
```

#### C. 단독 리토폴로지 (원본 `.glb/.obj/.ply` → 깔끔한 All-Quad `.obj`, CPU 전용 ~2.3초)
```powershell
.\quadforge.exe retopo .\raw_scan.glb -o .\clean_allquad.obj --target-faces 7000 --symmetry auto
```

#### D. 단독 네이티브 `xatlas` UV + 크랙 없는 PBR 베이크 (CPU 전용 ~1.5초)
```powershell
.\quadforge.exe bake --source .\highpoly_colored.glb --target .\clean_allquad.obj -o .\baked_out --tex-res 1024 --preview
```

---

## 유연한 리깅 프리셋 & 커스텀 TOML 규칙

특정 모델의 좌표를 코드에 하드코딩하지 않습니다! 에셋 성격에 맞는 프리셋을 고르거나 커스텀 TOML 파일만 넘기면 됩니다:

| 프리셋 | 추천 대상 | 동작 방식 |
| :--- | :--- | :--- |
| `--rig-preset organic` | 인간, 크리처, 부드러운 캐릭터 | 관절 주변 자연스러운 멀티본 블렌딩 |
| `--rig-preset hard-surface` | 갑옷 캐릭터, 치비 로봇, 마스코트 | 팔다리 경계 깔끔하게 분리 + 헬멧/바이저/흉갑 강체 고정 |
| `--rig-preset mecha` | 풀 메카닉 로봇, 기계 소품 | 파츠별 거의 완전 강체 바인딩 |
| `--rig-rules my_rules.toml` | 방패, 백팩, 날개, 안테나 등 커스텀 파츠 | TOML/JSON `[[regions]]`로 원하는 공간 영역만 본 고정 |

바로 복사해서 쓸 수 있는 템플릿: [`skills/quadforge/assets/custom-rig-rules.toml`](skills/quadforge/assets/custom-rig-rules.toml), [`skills/quadforge/assets/quadforge-config.toml`](skills/quadforge/assets/quadforge-config.toml).

---

## 실측 성능 벤치마크 (단일 EXE, RTX 5060 Ti 16GB)

| 단계 | 소요 시간 (여유 GPU 기준) | 출력 / 비고 |
| :--- | :---: | :--- |
| **TRELLIS.2 512** (이미지 → 3D PBR) | **~23.8초** | 67.5만 정점 / 137만 삼각형 고해상도 PBR |
| **Watertight SDF + Native QuadriFlow** | **~2.3초** | 7,328 Quads / 0 ExtraTris (OpenMP + 자동 대칭) |
| **Native `xatlas` UV + 1024 PBR 베이크** | **+0.0초** | CPU ~1.5초 작업을 UniRig과 병렬 중첩 |
| **UniRig** (자동 스켈레톤 + 스키닝) | **~34초** | 27~31 조인트 + 스킨 웨이트 |
| **UniMate** (텍스트 → 60f 모션 + Rigid-FK) | **~20초** | 60프레임 애니메이션 클립 |
| **합계 (2D 이미지 → 정적 PBR GLB)** | **~27~28초** | Python 없음 · Blender 없음 · cuBLAS 없음 |
| **합계 (2D 이미지 → 리깅+행동 GLB)** | **~80~85초** | 46.4 MB 단일 `quadforge.exe` |

---

## 소스에서 직접 빌드하기

### 1. 단독 엔진 빌드 (Windows / Linux / macOS — CUDA 불필요)
순수 Rust SDF + 네이티브 Blender `QuadriFlow` + 네이티브 `xatlas` + PBR 베이크 + Rigid-FK 리타겟팅 + GLB 출력기가 바로 빌드됩니다:
```bash
git clone https://github.com/miniminiminiminin/quadforge.git
cd quadforge
cargo build --release
```

### 2. 내장 CUDA 추론 포함 단일 EXE 빌드 (`--features embedded-cuda`)
CUDA Toolkit 12.6+ / 13.1(`nvcc`), MSVC 2022, 그리고 `QUADFORGE_TSR_SRC` & `QUADFORGE_TSR_BUILD` 경로가 필요합니다:
```powershell
$env:QUADFORGE_TSR_SRC   = "path\to\runtime_src"
$env:QUADFORGE_TSR_BUILD = "path\to\runtime_build"
$env:QUADFORGE_CUDA_ARCH = "sm_120"   # RTX 40 시리즈는 sm_89
cargo build --release --features embedded-cuda
.\scripts\package_dist.ps1
```

---

## AI 에이전트 스킬 내장

Claude Code, Codex, Antigravity에서 QuadForge를 자동으로 호출하게 만들려면 포함된 스킬을 설치하세요([`skills/quadforge/`](skills/quadforge/SKILL.md)):
```powershell
.\skills\quadforge\scripts\install.ps1
```

---

## 라이선스 & 크레딧

- **라이선스**: [`GPL-3.0-or-later`](LICENSE) (Blender `QuadriFlow` 통합 라이선스 준수).
- **내장 오픈소스 라이브러리**:
  - [QuadriFlow](https://github.com/hjwdzh/QuadriFlow) (Blender 통합, GPL-2.0-or-later / MIT) + [Eigen 3.4](https://eigen.tuxfamily.org/) (MPL-2.0) + [LEMON 1.3.1](https://lemon.cs.elte.hu/) (BSL-1.0)
  - [xatlas](https://github.com/jpcy/xatlas) (MIT)
  - [meshopt](https://github.com/zeux/meshoptimizer) (MIT)
- **지원 AI 모델**: [TRELLIS.2](https://github.com/microsoft/TRELLIS), [UniRig](https://github.com/VAST-AI-Research/UniRig), [UniMate](https://github.com/facebookresearch/unimate), [Flan-T5](https://huggingface.co/google/flan-t5-base).
- **제작 / 관리**: [@miniminiminiminin](https://github.com/miniminiminiminin) — QuadForge가 3D 작업 시간을 아껴주었다면 ⭐ 스타 한 번 눌러주세요!
