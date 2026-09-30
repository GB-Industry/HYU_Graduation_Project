# Bouldering Adaptive Control — Prototype v1

`Prototype v0`의 2D route proof-of-concept 다음 단계로, 승인된 프로젝트 설계의 **M0 Physics Foundation** 일부를 코드 형태로 만든 프로토타입입니다.

## 이번 버전 (v1.2: Visible Physics Foundation)이 검증하는 것

- `BoulderScene`을 simulation/planning 공통 scene 형식으로 사용
- `ClimberProfile`의 morphology / ROM / strength / mass가 생성되는 MuJoCo MJCF에 실제 반영
- GRASP / STEP / SMEAR / PRESS affordance 구분
- load, orientation, friction, profile grip capacity를 사용하는 breakable-grip 판단
- 같은 scene에서 서로 다른 profile의 MuJoCo model 생성
- MuJoCo 3.14.0 환경에서 model compile / stepping smoke test 완료
- **v1.2 신규**: Wall, Holds/Contact Regions, Humanoid Climber를 한 씬에서 보는 MuJoCo 3D Viewer (`scripts/view_scene.py`)
- **v1.2 신규**: 4개 엔드이펙터 사이트 (`left_hand_site`, `right_hand_site`, `left_foot_site`, `right_foot_site`) 명시 정의 및 고대비 시각화/좌표 쿼리
- **v1.2 신규**: 액추에이터가 사전 정의된 클라이밍 자세로 캐릭터를 안정적으로 구동하는 결정론적 PD 자세 제어 smoke test (`run_pose_control`)
- **v1.2 신규**: SSH 원격 세션 및 CI를 위한 완전한 headless 검증 지원

## 아직 하지 않는 것

- RL training
- 실제 climbing policy
- 실제 hand-to-hold temporary constraint 연결/해제
- 23–27 DoF 최종 humanoid (현재는 14 actuated DoF 축소 모델)
- DEADPOINT / DYNO
- High-level planning
- 3D reconstruction

따라서 이 버전의 그림 및 뷰어는 **학습 결과나 완성된 climbing policy가 아니라**, 물리 모델, 엔드이펙터 사이트, 액추에이터 제어의 안정성을 검증하는 Foundation 단계입니다.

## 실행

### 테스트 실행 (Headless / SSH 지원)
```powershell
$env:PYTHONPATH="src;.venv\Lib\site-packages;."
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 데모 스크립트 실행
```powershell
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
.venv\Scripts\python.exe scripts\view_scene.py --profile compact_strong --mode pose
```

옵션:
- `--profile {base, compact_strong, long_reach_lower_grip}`
- `--mode {pose, passive}` (pose: 결정론적 PD 자세 제어, passive: 중력 낙하)
- `--headless` (GUI 창 없이 모델/물리/사이트 무결성 검증)
- `--duration SECONDS` (지정 시간 후 자동 종료)

## 설계상 다음 단계

Prototype v1.3:
1. hand/hold grasp zone proximity + orientation 검사
2. temporary equality constraint를 이용한 GRASP attach/release
3. constraint/contact load를 breakable grip에 연결
4. STEP/SMEAR/PRESS를 실제 contact로 검증
5. fixed pose/contact smoke benchmark 저장

그 다음에야 `STATIC` single-transition Low-level RL로 넘어갑니다.

