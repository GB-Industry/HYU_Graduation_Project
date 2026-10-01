# Bouldering Adaptive Control — Prototype v1

`Prototype v0`의 2D route proof-of-concept 다음 단계로, 승인된 프로젝트 설계의 **M0 Physics Foundation** 일부를 코드 형태로 만든 프로토타입입니다.

## 이번 버전 (v1.5.3: Human Pose Realism & Transition Naturalization)이 검증하는 것

- `BoulderScene`을 simulation/planning 공통 scene 형식으로 사용
- **고충실도 인체형 휴머노이드 & 생체역학적 형태학 (25 Actuated DoF)**:
  - 인간적인 체형과 실루엣: 슬레이트 블루 클라이밍 팬츠(골반/대퇴/하퇴 근육 윤곽), 녹슨 테라코타 클라이밍 셔츠(광배근 V-테이퍼, 삼각근 캡), 비니/헤어 캡이 있는 두개골, 활대 경사형 목
  - 하향식(Downturned) 비브람 클라이밍 슈즈: 고마찰 밑창 박스, 턴다운 토우 타원체, 청록색 힐 텐션 랜드
  - 생체역학적 고관절 턴아웃(Turnout) 및 무릎 벽면 간격(Clearance) 자세 사전(Priors)을 통해 어색한 수평 다리 및 웅크린 관절 형태 해소
- **결정론적 자세 리타기팅 엔진 (`solve_retargeted_stance`, `StanceSpecification`)**:
  - 골반 벽면 거리, 횡방향 편향, 상체 요/피치 회전 편향을 반영한 고수준 스탠스 규격 정의
  - 감쇠 최소자승법(DLS) 자코비안 IK 및 영공간 투영(Nullspace projection)을 통해 1mm 이하 오차로 수렴
  - 프로파일 형태 변화(팔/다리 리치)에 따른 골반 위치 자동 적응
- **결정론적 3점 지지 벽면 안정성 (`simulate_three_point_support`)**:
  - 한 손 해제 후 인공적 루트 지지 없이 전신 중력 하에서 자유 루트 물리만으로 벽면 지지 유지 ($z_{\text{root}} > 1.0\,\text{m}$)
  - 지지측으로의 매끄러운 무게중심 이동을 통한 균형 유지
  - 실제 파지 하중 측정 및 파단 가능 그립(Breakable Grip) 물리 연동 확인
- **자연화된 단일 사지 리치 및 재부착 7단계 전이 (`simulate_single_limb_reach`)**:
  - 7단계 결정론적 전이 시퀀스:
    1. `initial_stance`: 균형 잡힌 4점 지지 스탠스 (H3, H4)
    2. `pre_shift`: 지지측(좌측)으로의 뚜렷한 골반/상체 무게중심 이동 및 해제 손 하중 경감 (>50% 감쇄)
    3. `release_limb`: `GraspManager.detach()`를 통한 물리적 구속 해제 및 가슴 안쪽으로의 수축
    4. `support_phase`: 안정적인 3점 자유 루트 지지 및 가슴 앞 대기 자세 (Ready Tuck)
    5. `reach_phase`: 목표 홀드(H5)를 향해 상체와 고관절이 협응하는 상방/측방 팔 뻗기
    6. `attach_phase`: 목표 홀드 도달, `can_attach()` 동적 자격 검사 및 `attach()` 구속 체결
    7. `stabilized_stance`: 새로운 홀드 구성(H3, H5)으로 안정화된 최종 4점 스탠스 안착
  - 오른손(RH -> H5) 및 왼손(LH -> H3) 양방향 대칭 전이 검증
- **오프스크린 시각 검증 및 파노라마 비교 몽타주 (`transition_montage.png`)**:
  - 7개 전이 핵심 프레임과 정보 카드를 결합한 4x2 파노라마 검증 몽타주 자동 생성
  - 1080p 오프스크린 프레임버퍼 기본 내장으로 SSH 헤드리스 환경에서 왜곡 없는 고품질 렌더링 지원

## 아직 하지 않는 것

- RL training (PPO, 정책 학습 등)
- 임의 경로에 대한 전역 모션 플래닝 (global pathfinding over arbitrary routes)
- DEADPOINT / DYNO
- 3D reconstruction

따라서 이 버전은 **학습 결과나 완성된 climbing policy가 아니라**, 자세 리타기팅, 3점 지지 안정성 및 단일 사지 리치/재부착 물리 기초를 검증하는 단계입니다.

## 실행

### 테스트 실행 (Headless / SSH 지원)
```powershell
$env:PYTHONPATH="src;.venv\Lib\site-packages;."
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 데모 스크립트 실행
```powershell
$env:PYTHONPATH="src;.venv\Lib\site-packages;."
.venv\Scripts\python.exe scripts\run_demo.py
```

생성물:
- `outputs/scene.json`
- `outputs/model_long_reach_lower_grip.xml`
- `outputs/model_compact_strong.xml`
- `outputs/profile_binding.png`
- `outputs/grip_demo.json`

### 오프스크린 시각 검증 렌더러 (SSH / Headless 환경 전용)
SSH 원격 터미널 환경 또는 로컬 GLFW GUI 디스플레이가 없는 환경에서 MuJoCo Offscreen Renderer API를 사용하여 정적 4점 스탠스 검증 이미지와 단일 사지 전이 비디오/키프레임을 생성할 수 있습니다:
```powershell
# 1. 전체 시각 검증 에셋 일괄 생성 (스탠스 이미지 + 전이 비디오/GIF + 6단계 키프레임)
.venv\Scripts\python.exe scripts\render_demo.py --mode all

# 2. 정적 4점 지지 스탠스 검증 이미지 생성
.venv\Scripts\python.exe scripts\render_demo.py --mode stance --profile compact_strong

# 3. 단일 사지 리치 및 재부착 6단계 전이 비디오 생성
.venv\Scripts\python.exe scripts\render_demo.py --mode transition --profile base
```

생성물 (`outputs/visual/`):
- `outputs/visual/stance_compact_strong.png` (1280x720 고해상도 정적 스탠스 검증 이미지)
- `outputs/visual/transition_base.mp4` (1280x720 @ 30fps 단일 사지 리치 및 재부착 전이 비디오)
- `outputs/visual/transition_base.gif` (30fps 애니메이션 GIF)
- `outputs/visual/transition_00_initial.png` (초기 4점 평형 스탠스)
- `outputs/visual/transition_01_release.png` (구속 해제 이벤트)
- `outputs/visual/transition_02_support.png` (3점 자유 루트 벽면 지지 유지)
- `outputs/visual/transition_03_reach.png` (탐색적 리치 궤적)
- `outputs/visual/transition_04_attach.png` (홀드 자격 판정 및 재부착)
- `outputs/visual/transition_05_stabilized.png` (안정화된 새 스탠스 안착)

### 3D 씬 뷰어 실행 (Local Windows Desktop)
로컬 윈도우 터미널(PowerShell 또는 CMD)에서 실행:
```powershell
# 1. 단일 사지 리치 전이 모드 (6단계 결정론적 전이 시퀀스 시각화)
.venv\Scripts\python.exe scripts\view_scene.py --profile base --mode transition

# 2. 정적 4점 지지 클라이밍 스탠스 모드 (양손 홀드 결합, 양발 디딤, 자유 루트 전신 중력 물리)
.venv\Scripts\python.exe scripts\view_scene.py --profile compact_strong --mode stance

# 3. 포즈/형태/사이트 검사 모드 (임시 루트 지지 활성화, 25관절 구동 및 타깃 포즈 시각화)
.venv\Scripts\python.exe scripts\view_scene.py --profile compact_strong --mode pose

# 4. 자유 물리 모드 (비구속 자유 루트 물리, 홀드 미결합 상태 낙하)
.venv\Scripts\python.exe scripts\view_scene.py --profile compact_strong --mode free
```

> **주의:** `--mode`는 MuJoCo GUI 창 안에서 변경하는 것이 아니라, **CLI 커맨드라인 옵션(`--mode transition`, `--mode stance`, `--mode pose`, `--mode free`)**으로 지정하여 실행합니다.

모드 설명:
- `--mode transition`: 단일 사지 해제, 3점 지지 유지, 탐색적 리치, 홀드 자격 판정 및 재부착, 안정화 스탠스 안착의 6단계 전이 과정을 시각화합니다.
- `--mode stance` (기본값): MuJoCo connect 구속을 통해 양손을 홀드(H3, H4)에 부착하고 양발을 홀드(H1, H2)에 지지한 상태에서, 임시 루트 지지 없이 순수 자유 루트와 중력 하에서 정적 벽면 지지 상태를 관찰합니다.
- `--mode pose`: 25개 관절 액추에이터 구동 및 엔드이펙터 사이트 시각적 디버깅을 위한 모드입니다. 자유 직립 밸런스 제어기가 아니므로, 시각 검사를 위해 임시 루트 지지가 적용됩니다.
- `--mode free` (또는 `passive`): 어떠한 루트 지지나 홀드 결합도 없는 실제 자유 루트 물리 모드입니다. 중력에 의해 바닥으로 낙하합니다.

기타 옵션:
- `--profile {base, compact_strong, long_reach_lower_grip}`
- `--headless` (GUI 창 없이 모델/물리/사이트/스탠스/전이 무결성 검증, SSH 환경용)
- `--duration SECONDS` (지정 시간 후 자동 종료)

## 설계상 다음 단계

Prototype v1.6:
1. Sequential hold-to-hold progression (multiple transitions along a route)
2. Feasibility evaluation & motion envelope analysis
3. Dynamic momentum transfer (deadpoint preparatory mechanics)
