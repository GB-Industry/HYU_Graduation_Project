# Bouldering Adaptive Control — Prototype v1

`Prototype v0`의 2D route proof-of-concept 다음 단계로, 승인된 프로젝트 설계의 **M0 Physics Foundation** 일부를 코드 형태로 만든 프로토타입입니다.

## 이번 버전이 검증하는 것

- `BoulderScene`을 simulation/planning 공통 scene 형식으로 사용
- `ClimberProfile`의 morphology / ROM / strength / mass가 생성되는 MuJoCo MJCF에 실제 반영
- GRASP / STEP / SMEAR / PRESS affordance 구분
- load, orientation, friction, profile grip capacity를 사용하는 breakable-grip 판단
- 같은 scene에서 서로 다른 profile의 MuJoCo model 생성
- MuJoCo가 설치된 환경에서는 model compile/physics stepping smoke test 가능

## 아직 하지 않는 것

- RL training
- 실제 climbing policy
- 실제 hand-to-hold temporary constraint 연결/해제
- 23–27 DoF 최종 humanoid (현재는 14 actuated DoF 축소 모델)
- DEADPOINT / DYNO
- High-level planning
- 3D reconstruction

따라서 이 버전의 그림은 **학습 결과나 자연스러운 climbing motion이 아니라**, profile parameter가 simulation model에 어떻게 연결되는지 보여주는 schematic입니다.

## 실행

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python scripts/run_demo.py
python -m unittest discover -s tests -v
```

생성물:

- `outputs/scene.json`
- `outputs/model_long_reach_lower_grip.xml`
- `outputs/model_compact_strong.xml`
- `outputs/profile_binding.png`
- `outputs/grip_demo.json`

## 설계상 다음 단계

Prototype v1.1 / M0 continuation:

1. generated MJCF를 실제 MuJoCo에서 compile/step
2. hand/hold grasp zone proximity + orientation 검사
3. temporary equality constraint를 이용한 GRASP attach/release
4. constraint/contact load를 breakable grip에 연결
5. STEP/SMEAR/PRESS를 실제 contact로 검증
6. fixed pose/contact smoke benchmark 저장

그 다음에야 `STATIC` single-transition Low-level RL로 넘어갑니다.


## v1.1 Windows runtime fix

MuJoCo 3.14 on Windows exposed a model-compilation issue in v1: `climber_root` owns the free joint but had no local mass/inertia. v1.1 adds a small explicit root/pelvis inertia so the free-root body is physically valid. Run the full test suite again on a machine with MuJoCo installed to verify runtime compilation/stepping.
