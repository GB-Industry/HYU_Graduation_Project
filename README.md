# Bouldering Adaptive Control — Prototype v1

`Prototype v0`의 2D route proof-of-concept 다음 단계로, 승인된 프로젝트 설계의 **M0 Physics Foundation** 일부를 코드 형태로 만든 프로토타입입니다.

## 이번 버전 (v1.3: Contact & Grasp Foundation)이 검증하는 것

- `BoulderScene`을 simulation/planning 공통 scene 형식으로 사용
- `ClimberProfile`의 morphology / ROM / strength / mass가 생성되는 MuJoCo MJCF에 실제 반영
- GRASP / STEP / SMEAR / PRESS affordance 구분
- Wall, Holds/Contact Regions, Humanoid Climber를 한 씬에서 보는 MuJoCo 3D Viewer (`scripts/view_scene.py`)
- 4개 엔드이펙터 사이트 (`left_hand_site`, `right_hand_site`, `left_foot_site`, `right_foot_site`) 명시 정의 및 고대비 시각화/좌표 쿼리
- 액추에이터가 사전 정의된 클라이밍 자세로 캐릭터를 안정적으로 구동하는 결정론적 PD 자세 제어 (`run_pose_control`)
- **v1.3 신규**: 결정론적 접촉 자격 평가 레이어 (`can_attach`) — 거리, 노멀 방향 일치도, 어포던스 적합성 검사
- **v1.3 신규**: 사전 선언된 MuJoCo `<connect>` equality constraint를 통한 런타임 손-홀드 부착/해제 (`GraspManager`) — 시뮬레이션 중 모델 재컴파일 없음
- **v1.3 신규**: `data.efc_force` 기반 실시간 구속 반력 측정 ($F_{\text{load}} = \|\mathbf{f}_{\text{eq}}\|$ in N)
- **v1.3 신규**: `GripController`와 연동된 파단 가능 그립(Breakable Grip) — 하중이 유효 파지력을 초과하면 결정론적 자동 탈락
- **v1.3 신규**: 프로파일 조건부 파지 실패 검증 — 동일 하중 조건(480N)에서 약한 그립 프로파일(`long_reach_lower_grip`)은 탈락하고 강한 그립 프로파일(`compact_strong`)은 유지
- **v1.3 신규**: 결정론적 정적 4점 지지 클라이밍 스탠스 (`simulate_static_stance`) — 루트 고정/안정화 없는 순수 자유 루트 + 전신 중력 하에서 벽면에 매달림 유지
- **v1.3 신규**: 3D 뷰어 `--mode stance` 지원 및 완전한 Headless SSH 검증

## 아직 하지 않는 것

- RL training (PPO, 정책 학습 등)
- 실제 climbing locomotion policy
- 23–27 DoF 최종 humanoid (현재는 14 actuated DoF 축소 모델)
- DEADPOINT / DYNO
- High-level planning
- 3D reconstruction

따라서 이 버전은 **학습 결과나 완성된 climbing policy가 아니라**, 정적 접촉/그립 역학 및 4점 지지 안정성을 검증하는 Contact & Grasp Foundation 단계입니다.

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

### 3D 씬 뷰어 실행 (Local Windows Desktop)
로컬 윈도우 터미널(PowerShell 또는 CMD)에서 실행:
```powershell
# 1. 정적 4점 지지 클라이밍 스탠스 모드 (v1.3 기본값: 양손 홀드 결합, 양발 디딤, 자유 루트 전신 중력 물리)
.venv\Scripts\python.exe scripts\view_scene.py --profile compact_strong --mode stance

# 2. 포즈/형태/사이트 검사 모드 (임시 루트 지지 활성화, 관절 구동 및 타깃 포즈 시각화)
.venv\Scripts\python.exe scripts\view_scene.py --profile compact_strong --mode pose

# 3. 자유 물리 모드 (비구속 자유 루트 물리, 홀드 미결합 상태 낙하)
.venv\Scripts\python.exe scripts\view_scene.py --profile compact_strong --mode free
```

> **주의:** `--mode`는 MuJoCo GUI 창 안에서 변경하는 것이 아니라, **CLI 커맨드라인 옵션(`--mode stance`, `--mode pose`, `--mode free`)**으로 지정하여 실행합니다.

모드 설명:
- `--mode stance` (v1.3 기본값): MuJoCo connect 구속을 통해 양손을 홀드(H3, H4)에 부착하고 양발을 홀드(H1, H2)에 지지한 상태에서, 임시 루트 지지 없이 순수 자유 루트와 중력 하에서 정적 벽면 지지 상태를 관찰합니다.
- `--mode pose`: 관절 액추에이터 구동 및 엔드이펙터 사이트 시각적 디버깅을 위한 모드입니다. 자유 직립 밸런스 제어기가 아니므로, 시각 검사를 위해 임시 루트 지지가 적용됩니다.
- `--mode free` (또는 `passive`): 어떠한 루트 지지나 홀드 결합도 없는 실제 자유 루트 물리 모드입니다. 중력에 의해 바닥으로 낙하합니다.

기타 옵션:
- `--profile {base, compact_strong, long_reach_lower_grip}`
- `--headless` (GUI 창 없이 모델/물리/사이트/스탠스 무결성 검증, SSH 환경용)
- `--duration SECONDS` (지정 시간 후 자동 종료)

## 설계상 다음 단계

Prototype v1.4:
1. Single limb reach kinematics & IK
2. 3-point contact support load redistribution
3. Transition feasibility evaluation (reach + static balance + grip capacity)
4. Deterministic hold-to-hold transition verification

