# 🤖 physical-ai-amr-lab

> **MuJoCo 2바퀴 AMR(자율주행 물류로봇) 물리 모델 → 16조건 벤치마크 → PPO 강화학습 주행 제어 → 100회 OOD 스트레스 테스트 → Docker MySQL 적재·분석**까지 한 저장소에서 재현하는 Physical AI 실습 프로젝트

![100-episode OOD stress test](results/rl_domain_rand_heatmap.png)

---

## 📌 핵심 결과 한눈에

| 단계 | 내용 | 실측 결과 |
| --- | --- | --- |
| **1. 물리 모델** | MuJoCo 2바퀴 AMR + 화물 박스(`freejoint`), 마찰·경사·적재·화물 마찰 파라미터화 (`amr_model.py`) | `timestep 0.002s` · `integrator="implicitfast"` · 속도 액추에이터 `kv=0.5` |
| **2. 16조건 벤치마크** | 마찰 5 · 적재 5 · 경사 6 조건, 2초 직진 주행 (`generate_report.py`) | 마찰 `1.0→0.05`: **0.84m → 0.67m** · 적재 `5→30kg`: **0.84m → 0.73m** · 경사 `0→15°`: **0.84m → 0.47m** |
| **3. PPO 주행 제어** | `AmrCargoEnv`(Gymnasium) + Stable-Baselines3 PPO, 도메인 랜덤화 학습 25,000 timesteps (`train_amr_ppo.py`) | 5° 경사 · 10kg · 화물 마찰 0.5에서 **`reason=reached` · `dist=0.15m` · `reward=38.50`** |
| **4. 100회 OOD 스트레스 테스트** | 학습 범위 밖 조건(경사 0~15° · 적재 5~30kg · 화물 마찰 0.1~0.8 · 바닥 마찰 0.2~1.0) 100회 평가 (`eval_domain_rand.py`) | 도착 **43** / 낙하 **30** / 초과 **27** — **0~5° 100.0%(26/26) · 5~10° 41.0%(16/39) · 10~15° 2.9%(1/35)** |
| **5. Docker MySQL 적재·분석** | MySQL 8.0 · 3테이블(`runs` · `amr_benchmarks` · `rl_episodes`) (`docker-compose.yml`, `scripts/load_to_mysql.py`) | 벤치마크 16행 + RL 100행 = **116행 적재**, `GROUP BY` 분석 SQL 출력 |

### 16조건 물리 벤치마크

![16-condition benchmark](results/amr_benchmark.png)

- `friction` 1.0 → 0.05에서도 0.67m 이상 전진(빙판 조건에서 슬립이 커지며 거리 감소)
- `payload_kg` 5 → 30kg에서 0.84m → 0.73m (적재 무게에 따른 가속 저하)
- `slope_deg` 0 → 15°에서 0.84m → 0.47m (오르막 경사에서 중력 성분만큼 손실)

### 100회 OOD 스트레스 테스트 — 어디까지 버티는가

| 경사 구간 | 성공률 | 실패 내역 |
| --- | --- | --- |
| 0~5° | **100.0%** (26/26) | — |
| 5~10° | **41.0%** (16/39) | 시간 초과 16 · 화물 낙하 7 |
| 10~15° | **2.9%** (1/35) | 화물 낙하 23 · 시간 초과 11 |

| 결과 | 건수 | 평균 경사 | 평균 화물 마찰 | 평균 적재 | 평균 스텝 |
| --- | --- | --- | --- | --- | --- |
| 도착 (`reached`) | 43 | 4.35° | 0.425 | 14.0kg | 177.9 |
| 화물 낙하 (`cargo_dropped`) | 30 | 12.11° | 0.389 | 19.5kg | 67.6 |
| 시간 초과 (`timeout`) | 27 | 9.17° | 0.527 | 18.4kg | 250.0 |

> **인사이트** — 5~10° 구간은 *시간 초과*(속도·토크 부족)가 주원인, 10~15° 구간은 *화물 낙하*(평균 67.6스텝 만에 탈락)가 주원인.
> 학습 범위(0~10°) 안에서는 안정적이지만 **6° 이상부터 성공률이 계단식으로 하락**하므로, 다음 단계에서는 경사 6° 이상 자동 감속과 OOD 재학습이 필요합니다.

---

## 🗂 저장소 구조

```
physical-ai-amr-lab/
├── amr_model.py             # MuJoCo 2바퀴 AMR 모델 (+ 화물 박스 옵션)
├── amr_rl_env.py            # Gymnasium 환경 AmrCargoEnv (obs 8-dim, action 2-dim)
├── train_amr_ppo.py         # PPO 도메인 랜덤화 학습 → rl/ppo_amr.zip
├── watch_amr_ppo.py         # 학습된 정책 3D 뷰어 재생 (+ 초록 목표 비콘)
├── eval_domain_rand.py      # 100회 OOD 스트레스 테스트 → CSV + 히트맵
├── generate_report.py       # 16조건 벤치마크 → CSV + 3단 그래프
├── view_bench.py            # CLI 옵션으로 모델 3D 뷰어 실행
├── docker-compose.yml       # MySQL 8.0 (db/schema.sql 자동 적용)
├── .env.example             # 환경변수 템플릿 (.env는 gitignore)
├── db/
│   └── schema.sql           # runs · amr_benchmarks · rl_episodes 3테이블
├── scripts/
│   └── load_to_mysql.py     # CSV → MySQL 적재 + GROUP BY 분석 SQL
├── rl/
│   ├── train_cartpole.py    # CartPole-v1 PPO 워밍업 학습
│   └── watch_cartpole.py    # CartPole-v1 PPO 재생
├── results/                 # 실측 산출물 (CSV · PNG)
│   ├── amr_benchmark.csv
│   ├── amr_benchmark.png
│   ├── rl_domain_rand_100.csv
│   └── rl_domain_rand_heatmap.png
├── tests/                   # pytest: 벤치마크 9건 + 화물 안정성 3건
│   ├── test_amr_bench.py    # 마찰 3 · 적재 3 · 경사 3
│   └── test_cargo.py        # 평지 1 · 15° 경사 2
└── basics/                  # 초기 MuJoCo 기초 실습 (상자 낙하 · 마찰 벤치마크 · 뷰어)
    ├── box.xml
    ├── test_amr.py
    ├── test_drop.py
    └── view_amr.py
```

---

## 🧩 SW 아키텍처

```mermaid
flowchart TD
    M["amr_model.py<br/>make_amr_model(friction, slope_deg, payload_kg, with_cargo, cargo_friction)"]

    M --> G["generate_report.py<br/>16조건 결정론적 벤치마크"]
    M --> V["view_bench.py<br/>CLI 3D 뷰어"]
    M --> E["amr_rl_env.py<br/>AmrCargoEnv (Gymnasium)"]

    E --> T["train_amr_ppo.py<br/>PPO + domain randomization (25k steps)"]
    T --> Z["rl/ppo_amr.zip (gitignored)"]
    Z --> W["watch_amr_ppo.py<br/>3D 뷰어 재생 + 목표 비콘"]
    Z --> O["eval_domain_rand.py<br/>100회 OOD 평가"]

    G --> R1["results/amr_benchmark.csv · .png"]
    O --> R2["results/rl_domain_rand_100.csv · heatmap.png"]

    R1 --> L["scripts/load_to_mysql.py<br/>적재 + GROUP BY 분석 SQL"]
    R2 --> L
    L --> DB[("MySQL 8.0 (Docker)<br/>runs · amr_benchmarks · rl_episodes")]
```

**환경·보상 설계 (`amr_rl_env.py`)**

- **관측 (8-dim)**: `[dx, dy, sin(yaw), cos(yaw), vx, vy, cargo_dx, cargo_dz]`
- **행동 (2-dim)**: 좌·우 바퀴 목표 각속도 `[-1, 1] × 6 rad/s`, 10 substep = `0.02s`(50Hz), 에피소드 최대 250스텝
- **보상**: 전진 progress `× 15` − jerk 페널티 `0.05` − 스텝 비용 `0.01` / 목표 도달(`dist < 0.15m`) `+20` / 화물 낙하 `−10` (에피소드 종료)
- **도메인 랜덤화 (학습)**: 바닥 마찰 `0.3~1.0` · 경사 `0~10°` · 적재 `5~20kg` · 화물 마찰 `0.2~0.8`
- **OOD 평가 (스트레스)**: 바닥 마찰 `0.2~1.0` · 경사 `0~15°` · 적재 `5~30kg` · 화물 마찰 `0.1~0.8` (seed 42)

---

## 🚀 Quick Start

> 모든 명령은 **저장소 루트**에서 실행합니다. (스크립트가 `results/`, `rl/` 상대 경로를 사용)

```bash
git clone https://github.com/HALYNNN/physical-ai-amr-lab.git
cd physical-ai-amr-lab
pip install mujoco gymnasium stable-baselines3 matplotlib numpy pymysql python-dotenv
```

### 1) 16조건 물리 벤치마크

```bash
python generate_report.py          # → results/amr_benchmark.csv, results/amr_benchmark.png
python view_bench.py --slope 5 --payload 10 --cargo --cargo-friction 0.5   # 3D 뷰어
```

### 2) PPO 학습 → 3D 재생 → 100회 OOD 평가

```bash
python train_amr_ppo.py            # → rl/ppo_amr.zip (25,000 timesteps)
python watch_amr_ppo.py            # 5° · 10kg · 화물 마찰 0.5 조건 3D 재생 (초록 목표 비콘)
python eval_domain_rand.py         # → results/rl_domain_rand_100.csv, rl_domain_rand_heatmap.png
```

> `rl/*.zip`은 바이너리 산출물이라 저장소에 커밋하지 않습니다. `watch_amr_ppo.py`·`eval_domain_rand.py` 전에 `train_amr_ppo.py`로 먼저 학습하세요.

### 3) CartPole-v1 PPO 워밍업

```bash
python rl/train_cartpole.py        # → rl/ppo_cartpole.zip
python rl/watch_cartpole.py
```

### 4) Docker MySQL 적재·분석

```bash
cp .env.example .env               # 원하는 비밀번호로 수정 (.env는 gitignore)
docker compose up -d               # MySQL 8.0 + db/schema.sql 자동 적용
python scripts/load_to_mysql.py    # 16 + 100 = 116행 적재 + GROUP BY 분석 출력
```

### 5) 테스트

```bash
python -m pytest tests/            # 벤치마크 9건 + 화물 안정성 3건
python -m pytest basics/           # 초기 MuJoCo 기초 실습 (상자 낙하 · 마찰)
```

---

## 🛠 트러블슈팅

| 증상 | 원인 | 해결 |
| --- | --- | --- |
| `WARNING: Nan, Inf or huge value in QACC at DOF 0` (시뮬레이션 발산) | explicit 적분기 + 강한 속도 제어(높은 `kv`) + 부족한 감쇠 | `integrator="implicitfast"`, `timestep=0.002`, 바퀴 관절 `damping=0.05`, velocity 액추에이터 `kv=0.5`, `forcerange="-2 2"` |
| 보조바퀴(캐스터)가 바닥에 붙어 브레이크처럼 동작 | MuJoCo 기본 마찰 결합 규칙이 `max()` — 마찰 0.001인 캐스터가 바닥 마찰(1.0)을 그대로 물려받음 | 캐스터·화물 geom에 `priority="1"`을 지정해 낮은 마찰이 실제로 적용되도록 수정 |
| `RuntimeError: PytorchStreamReader failed reading file .data/serialization_id` | PyTorch 2.16 + SB3 2.9.2에서 zip 체크포인트 로드 호환 문제 | `zipfile`로 `policy.pth`만 꺼내 `torch.load(..., weights_only=True)` → `model.policy.load_state_dict()` (`watch_amr_ppo.py` · `eval_domain_rand.py` · `rl/watch_cartpole.py`) |
| `ERROR 1146 (42S02): Table '...' doesn't exist` | `schema.sql`이 compose의 초기화 마운트 경로(`docker-entrypoint-initdb.d`) 밖에 있었음 | 스키마를 `db/schema.sql`로 두고 `./db/schema.sql:/docker-entrypoint-initdb.d/01_schema.sql`로 마운트 |

> **알려진 한계** — 15° 경사 · 화물 마찰 0.1 조건에서는 화물이 실제로 미끄러져 낙하하며, `tests/test_cargo.py`의 해당 케이스도 실패로 남겨 한계를 숨기지 않고 기록했습니다.

---

## 🧭 다음 확장 계획

1. **스마트 물류창고 미션 시뮬레이터 (1대 완성)**
   - 창고 맵 `warehouse_world.py`: 선반(랙) · 메인/교차 통로 · 경사로(0~10°) · 충전 스테이션 · 동적 장애물
   - 미션 상태머신 `IDLE → TO_PICKUP → CARRYING(경사로 감속) → TO_DROP → TO_CHARGE`
   - OOD 결과 반영: **경사 6° 이상 자동 감속**, 배터리 모델(주행 거리·적재 무게 비례 소모, 20% 이하 시 충전소 복귀)
   - MySQL에 `missions` · `robot_telemetry` · `robot_events` 테이블 추가 + FastAPI 웹 대시보드
2. **멀티 AMR 2~3대 관제·충돌 회피**
   - 동일 창고 맵에서 `AMR-1` · `AMR-2` · `AMR-3` 동시 주행, 안전 반경 기반 충돌 제어
   - 우선순위 규칙(적재 중 > 빈 차 > 배터리 부족) 양보/정지, 정체 시 교착 감지·우회 경로 재할당
   - 새 미션을 가장 가깝고 배터리 여유 있는 로봇에 자동 배정 + `pytest` 시나리오 검증
3. **가상 카메라 비전 인식 + 자율 주행**
   - MuJoCo 전방 가상 카메라 RGB + Depth 렌더링
   - OpenCV 색·윤곽 기반 표지판/레인 검출 → 경량 YOLO 장애물 검출
   - 장애물 거리 기반 감속/정지, `STOP` 표지판 인식 시 일시 정지, 조건별 검출률 리포트

---

## 🧰 기술 스택

`Python` · `MuJoCo` · `Gymnasium` · `Stable-Baselines3 (PPO)` · `PyTorch` · `NumPy` · `Matplotlib` · `Docker Compose` · `MySQL 8.0` · `PyMySQL` · `pytest`
